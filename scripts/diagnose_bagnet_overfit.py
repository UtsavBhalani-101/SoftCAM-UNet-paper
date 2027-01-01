"""Balanced training-set memorization diagnostic, NOT held-out evaluation.

Run with torchrun on two GPUs, or plain Python on CPU. No augmentation,
regularization, pretrained weights, AMP, or LR decay. A pass is a diagnostic
gate, not evidence of generalization. Repeat with different --lr values.
"""
import argparse
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset, DistributedSampler
from run_bagnet_softcam_global_context_aptos import Images, evaluate, dump
from src.models.bagnet_softcam_global_context import BagNetSoftCAMGlobalContext


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--per-class', type=int, default=10)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--micro-batch', type=int, default=2)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if min(a.per_class,a.epochs,a.micro_batch)<1 or a.size<33 or not np.isfinite(a.lr) or a.lr<=0:
        p.error('Invalid dimensions or learning rate')
    rank, world = int(os.getenv('RANK',0)), int(os.getenv('WORLD_SIZE',1))
    device = torch.device('cuda',int(os.getenv('LOCAL_RANK',0))) if torch.cuda.is_available() else torch.device('cpu')
    if device.type=='cuda': torch.cuda.set_device(device)
    if world>1: dist.init_process_group('nccl' if device.type=='cuda' else 'gloo')
    try:
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
        data = Images(a.data_dir,a.size,False)
        if data.df.id_code.duplicated().any(): raise ValueError('Duplicate image IDs in metadata')
        if not data.df.diagnosis.isin(range(5)).all(): raise ValueError('Labels must be integers 0..4')
        # Use only the original TRAIN partition: do not consume held-out images.
        order=torch.randperm(len(data),generator=torch.Generator().manual_seed(a.seed)).tolist()
        original_train=order[:int(.8*len(order))]
        ids=[]
        for grade in range(5):
            candidates=[i for i in original_train if int(data.df.iloc[i].diagnosis)==grade]
            if len(candidates)<a.per_class: raise ValueError(f'Insufficient training images for grade {grade}')
            ids.extend(candidates[:a.per_class])
        if len(ids)%world: raise ValueError('Selected sample count must divide world size')
        for i in ids:
            x,y=data[i]
            if not torch.isfinite(x).all(): raise ValueError(f'Nonfinite image: {i}')
            if y!=int(data.df.iloc[i].diagnosis): raise ValueError('Label mismatch')
        if rank==0 and a.output.exists(): raise ValueError('Use a new output directory')
        if rank==0:
            a.output.mkdir(parents=True)
            dump(a.output/'config.json',{**vars(a),'data_dir':str(a.data_dir),'output':str(a.output),'world_size':world,'evaluation':'same balanced training images; NOT validation'})
            data.df.iloc[ids].assign(source_index=ids).to_csv(a.output/'selected_images.csv',index=False)
            from PIL import Image, ImageDraw
            sheet=Image.new('RGB',(5*160,a.per_class*150),'white')
            draw=ImageDraw.Draw(sheet)
            for j,i in enumerate(ids):
                row=data.df.iloc[i]
                with Image.open(a.data_dir/'train_images'/f'{row.id_code}.png') as im:
                    tile=im.convert('RGB');tile.thumbnail((155,125))
                cx,cy=(j//a.per_class)*160,(j%a.per_class)*150
                sheet.paste(tile,(cx,cy));draw.text((cx,cy+126),f'{row.id_code} g{row.diagnosis}',fill='black')
            sheet.save(a.output/'label_contact_sheet.png')
        if world>1: dist.barrier()
        subset=Subset(data,ids)
        sampler=DistributedSampler(subset,seed=a.seed) if world>1 else None
        loader=DataLoader(subset,batch_size=a.micro_batch,sampler=sampler,shuffle=sampler is None,num_workers=a.workers)
        scoring=DataLoader(subset,batch_size=a.micro_batch,num_workers=a.workers)
        model=BagNetSoftCAMGlobalContext(mode='local').to(device)
        if world>1 and device.type=='cuda': model=torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        wrapped=DDP(model,device_ids=[device.index] if device.type=='cuda' else None) if world>1 else model
        optimizer=torch.optim.SGD(model.parameters(),lr=a.lr,momentum=.9,nesterov=True,weight_decay=0.)
        success=0; best_acc=0.; history=[]
        for epoch in range(a.epochs):
            wrapped.train()
            if sampler is not None: sampler.set_epoch(epoch)
            for step,(x,y) in enumerate(loader):
                optimizer.zero_grad(set_to_none=True)
                loss=torch.nn.functional.cross_entropy(wrapped(x.to(device))['logits'],y.to(device))
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite CE')
                loss.backward()
                grads=model.local_head.weight.grad.flatten(1).norm(dim=1)
                if not torch.isfinite(grads).all(): raise RuntimeError('Nonfinite classifier gradient')
                if epoch==0 and step==0:
                    before=model.local_head.weight.detach().clone()
                    if not (grads>0).all(): raise RuntimeError('A grade head has zero gradient')
                optimizer.step()
                if epoch==0 and step==0 and rank==0:
                    dump(a.output/'gradient_check.json',{'grade_head_gradient_norms':grads.tolist(),'classifier_update_norm':float((model.local_head.weight-before).norm().detach())})
            stop=torch.zeros(1,device=device,dtype=torch.int64)
            if rank==0:
                metrics=evaluate(model,scoring,device)
                record={'epoch':epoch+1,'training_set_evaluation':metrics}
                history.append(record)
                passed=metrics['accuracy']>=.98 and min(metrics['recall_by_grade'])>=.9
                success=success+1 if passed else 0
                if metrics['accuracy']>=best_acc:
                    best_acc=metrics['accuracy']
                    torch.save({'model':model.state_dict(),'epoch':epoch+1,'config':vars(a)},a.output/'best_model.pt')
                print(f"epoch {epoch+1}: train-set CE {metrics['loss']:.4f}, accuracy {metrics['accuracy']:.3f}, recall {metrics['recall_by_grade']}",flush=True)
                dump(a.output/'history.json',history)
                if success>=3 or epoch+1==a.epochs:
                    dump(a.output/'summary.json',{'passed':success>=3,'best_training_accuracy':best_acc,'epochs':epoch+1,'final':metrics,'interpretation':'Memorization only; not generalization. A failure needs diagnosis, not an automatic architecture rejection.'})
                    print('PASS: balanced memorization' if success>=3 else 'NOT PASSED: inspect learning curves and per-grade recall',flush=True)
                    stop.fill_(1)
            if world>1: dist.broadcast(stop,src=0)
            if stop.item(): break
    finally:
        if dist.is_initialized(): dist.destroy_process_group()


if __name__=='__main__': main()

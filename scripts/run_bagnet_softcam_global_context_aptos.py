"""Train BagNet + SoftCAM + multi-scale global context on APTOS. Use torchrun for DDP, python for a single device."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, Subset, DistributedSampler
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.bagnet_softcam_global_context import BagNetSoftCAMGlobalContext
from run_bcos_bagnet_aptos import compute_all_metrics


class Images(Dataset):
    def __init__(self, root, size, training):
        self.root = root
        self.df = pd.read_csv(root / "train.csv")
        # Match data_transforms in the archived sparse APTOS configuration.
        ops = []
        if training:
            ops = [
                T.RandomApply([T.RandomResizedCrop(size, scale=(.8,1.2), ratio=(.7,1.3))], p=.5),
                T.RandomHorizontalFlip(.5), T.RandomVerticalFlip(.5),
                T.RandomApply([T.ColorJitter(.2,.2,.2,.1)], p=.5),
                T.RandomApply([T.RandomRotation((-30,30),fill=0)], p=.5),
                T.RandomApply([T.RandomAffine(0,translate=(.1,.1),fill=0)], p=.5),
            ]
        self.transform = T.Compose(ops + [T.Resize(size), T.ToTensor(), T.CenterCrop(size),
            T.Normalize([.485,.456,.406], [.229,.224,.225])])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        with Image.open(self.root / "train_images" / f"{row.id_code}.png") as image:
            x = self.transform(image.convert("RGB"))
        return x, int(row.diagnosis)


def dump(path, value):
    # Use null for undefined AUC instead of non-standard JSON NaN.
    def clean(v):
        if isinstance(v, dict): return {k: clean(x) for k,x in v.items()}
        if isinstance(v, list): return [clean(x) for x in v]
        if isinstance(v, float) and not math.isfinite(v): return None
        return v
    path.write_text(json.dumps(clean(value), indent=2) + chr(10))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    logits, labels, parts = [], [], []
    loss_sum = 0.
    for x,y in loader:
        out = model(x.to(device))
        loss_sum += nn.functional.cross_entropy(out["logits"], y.to(device), reduction="sum").item()
        logits.append(out["logits"].cpu())
        parts.append(out["contributions"].cpu())
        labels.append(y)
    logits, labels, parts = torch.cat(logits), torch.cat(labels), torch.cat(parts)
    metrics = compute_all_metrics(logits.softmax(1).numpy(), logits.argmax(1).numpy(), labels.numpy())
    metrics["loss"] = loss_sum / len(labels)
    metrics["mean_abs_branch_contributions"] = parts.abs().mean((0,2)).tolist()
    metrics["branch_removal_qwk"] = {}
    for i,name in enumerate(model.active_names):
        reduced = logits - parts[:,i]
        metrics["branch_removal_qwk"][name] = compute_all_metrics(
            reduced.softmax(1).numpy(), reduced.argmax(1).numpy(), labels.numpy())["qwk"]
    return metrics


def build_model(args, for_inference=False):
    if getattr(args, "architecture", "bagnet_global") == "softcam_chen":
        from src.models.softcam_chen_decoder import SoftCAMChenDecoder
        return SoftCAMChenDecoder(pretrained=args.pretrained and not for_inference,
                                  variant=args.decoder_variant, pooling=args.pooling, lse_r=args.lse_r)
    if getattr(args,"architecture","bagnet_global")=="bagnet_kan":
        from src.models.bagnet_softcam_kan import BagNetSoftCAMKAN
        return BagNetSoftCAMKAN(head=args.evidence_head,bottleneck=args.kan_bottleneck,
            hidden=args.kan_hidden,grid_size=args.kan_grid,chunk_size=args.spatial_chunk)
    if getattr(args,"architecture","bagnet_global")=="proto_bagnet":
        from src.models.proto_bagnet_softcam import ProtoBagNetSoftCAM
        return ProtoBagNetSoftCAM(channels=args.proto_channels,per_class=args.prototypes_per_class,
                                 topk=args.proto_topk)
    return BagNetSoftCAMGlobalContext(mode=args.mode)


def main(architecture="bagnet_global"):
    p = argparse.ArgumentParser(description={
        "softcam_chen": "Train SoftCAM + Chen decoder on APTOS",
        "bagnet_kan": "Train BagNet + SoftCAM spatial KAN or matched MLP on APTOS",
        "proto_bagnet": "Train Proto-BagNet with prediction-linked spatial grade evidence",
    }.get(architecture,__doc__))
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["fusion","local","global"], default="fusion")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32, help="Effective global batch")
    p.add_argument("--micro-batch", type=int, default=4, help="Images per rank")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--lambda-l1", type=float, default=4e-6)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--local-checkpoint", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--decoder-variant", choices=["refined","fusion_only","baseline"], default="refined")
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--lambda-l2", type=float, default=0.)
    p.add_argument("--consistency", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--pooling", choices=["avg","lse"], default="avg")
    p.add_argument("--lse-r", type=float, default=3.)
    p.add_argument("--evidence-head",choices=["kan","mlp"],default="kan")
    p.add_argument("--kan-bottleneck",type=int,default=16)
    p.add_argument("--kan-hidden",type=int,default=16)
    p.add_argument("--kan-grid",type=int,default=5)
    p.add_argument("--spatial-chunk",type=int,default=1024)
    p.add_argument("--proto-channels",type=int,default=16)
    p.add_argument("--prototypes-per-class",type=int,default=2)
    p.add_argument("--proto-topk",type=int,default=5)
    p.set_defaults(architecture=architecture)
    if architecture=="proto_bagnet": p.set_defaults(lambda_l1=0.)
    if architecture=="softcam_chen":
        p.set_defaults(lambda_l1=1e-4, lambda_l2=1e-4, pooling="lse")
    args = p.parse_args()
    if not (args.data_dir / "train.csv").is_file() or not (args.data_dir / "train_images").is_dir():
        p.error(
            f"APTOS root must contain train.csv and train_images/: {args.data_dir}. "
            "Check the mounted dataset path. Kaggle competition inputs may be under "
            "/kaggle/input/competitions/aptos2019-blindness-detection."
        )
    if architecture=="softcam_chen" and (args.mode!="fusion" or args.local_checkpoint):
        p.error("Chen decoder uses --decoder-variant and does not accept a BagNet checkpoint")
    if architecture=="softcam_chen" and args.decoder_variant=="baseline":
        args.lambda_l1 = args.lambda_l2 = 0.

    if architecture=="bagnet_kan" and (args.pooling!="avg" or args.pretrained or args.mode!="fusion"):
        p.error("Spatial KAN uses average pooling and random initialization; optional --local-checkpoint loads backbone only")
    if architecture=="proto_bagnet" and (args.pooling!="avg" or args.pretrained or args.local_checkpoint or args.mode!="fusion" or args.lambda_l1!=0):
        p.error("Prototype variant uses its own losses, average evidence pooling and random initialization")
    world = int(os.environ.get("WORLD_SIZE",1))
    rank = int(os.environ.get("RANK",0))
    local_rank = int(os.environ.get("LOCAL_RANK",0))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda": torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=2))
    try:
        run(args, rank, world, device)
    finally:
        if dist.is_initialized(): dist.destroy_process_group()


def run(args, rank, world, device):
    if min(args.epochs, args.batch_size, args.micro_batch) < 1 or args.size < 33:
        raise ValueError("Positive epochs/batches and image size >=33 are required")
    if args.batch_size % (args.micro_batch * world):
        raise ValueError("Effective batch must be divisible by micro-batch times world size")
    accumulation = args.batch_size // (args.micro_batch * world)
    if accumulation < 1: raise ValueError("Effective batch too small")
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    source = Images(args.data_dir, args.size, True)
    val_source = Images(args.data_dir, args.size, False)
    indices = torch.randperm(len(source), generator=torch.Generator().manual_seed(args.seed)).tolist()
    cut = int(.8 * len(indices))
    train_ids, val_ids = indices[:cut], indices[cut:]
    if args.smoke: train_ids, val_ids = train_ids[:32], val_ids[:16]
    if not val_ids: raise ValueError("Empty validation split")
    training = Subset(source,train_ids)
    sampler = DistributedSampler(training, seed=args.seed, drop_last=True) if world>1 else None
    loader = DataLoader(training, batch_size=args.micro_batch, sampler=sampler,
                        shuffle=sampler is None, drop_last=True, num_workers=args.workers)
    if not len(loader): raise ValueError("No full training batch")
    validation = DataLoader(Subset(val_source,val_ids), batch_size=args.micro_batch, num_workers=args.workers)
    model = build_model(args)
    if args.local_checkpoint:
        model.load_sparse_local(torch.load(args.local_checkpoint,map_location="cpu",weights_only=True))
    model.to(device)
    if world>1 and device.type=="cuda": model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    wrapped = DDP(model,device_ids=[device.index] if device.type=="cuda" else None) if world>1 else model
    optimizer = torch.optim.SGD(model.parameters(),lr=args.lr,momentum=.9,nesterov=True,weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda epoch: max(.1, .5*(1+math.cos(math.pi*epoch/args.epochs))))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type=="cuda")
    start, best = 0, -float("inf")
    if args.resume:
        state = torch.load(args.resume,map_location=device,weights_only=False)
        for key in ("mode","size","batch_size","micro_batch","seed","epochs","lambda_l1","lr","architecture","decoder_variant","lambda_l2","consistency","pooling","lse_r"):
            if state["config"].get(key, {"pooling":"avg","lse_r":3.}.get(key)) != getattr(args,key): raise ValueError(f"Resume mismatch: {key}")
        if args.architecture=="bagnet_kan":
            for key in ("evidence_head","kan_bottleneck","kan_hidden","kan_grid"):
                if state["config"][key]!=getattr(args,key): raise ValueError(f"Resume mismatch: {key}")
        if args.architecture=="proto_bagnet":
            for key in ("proto_channels","prototypes_per_class","proto_topk"):
                if state["config"][key]!=getattr(args,key): raise ValueError(f"Resume mismatch: {key}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best = state["epoch"], state["best_qwk"]
    if rank==0:
        args.output.mkdir(parents=True,exist_ok=True)
        dump(args.output/"config.json",dict(vars(args), data_dir=str(args.data_dir),output=str(args.output),
             local_checkpoint=str(args.local_checkpoint) if args.local_checkpoint else None,
             resume=str(args.resume) if args.resume else None,world_size=world))
        dump(args.output/"split.json",{"train":train_ids,"validation":val_ids})
    for epoch in range(start,args.epochs):
        if sampler is not None: sampler.set_epoch(epoch)
        wrapped.train()
        optimizer.zero_grad(set_to_none=True)
        total, seen = 0.,0
        for step,(x,y) in enumerate(loader):
            group_start = step // accumulation * accumulation
            group_size = min(accumulation,len(loader)-group_start)
            sync = step-group_start+1 == group_size
            with wrapped.no_sync() if world>1 and not sync else nullcontext():
                with torch.autocast(device_type=device.type, enabled=args.amp and device.type=="cuda"):
                    out = wrapped(x.to(device))
                    ce = nn.functional.cross_entropy(out["logits"],y.to(device))
                    loss = ce + args.lambda_l1 * model.sparsity(out)
                    if args.architecture=="proto_bagnet":
                        loss = loss + model.prototype_loss(out,y.to(device))
                    if args.architecture=="softcam_chen":
                        loss = loss + model.auxiliary(out,y.to(device)) + args.lambda_l2*model.elastic_l2(out)
                        if args.consistency:
                            loss = loss + model.consistency(out)
                scaler.scale(loss/group_size).backward()
            if sync:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total += loss.item()*len(y)
            seen += len(y)
            if rank==0 and step%20==0:
                print(f"epoch {epoch+1} batch {step}/{len(loader)} rank-0 CE {ce.item():.4f}",flush=True)
        totals = torch.tensor([total,seen],device=device,dtype=torch.float64)
        if world>1: dist.all_reduce(totals)
        scheduler.step()
        if rank==0:
            metrics = evaluate(model,validation,device)
            improved = metrics["qwk"] > best
            best = max(best,metrics["qwk"])
            state = {"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                     "scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),
                     "epoch":epoch+1,"best_qwk":best,"config":vars(args)}
            temp = args.output/"checkpoint.tmp"
            torch.save(state,temp)
            temp.replace(args.output/"checkpoint.pt")
            if improved: torch.save(state,args.output/"best_model.pt")
            dump(args.output/f"epoch_{epoch+1:02d}.json",
                 {"epoch":epoch+1,"train_loss":totals[0].item()/totals[1].item(),
                  "validation":metrics,"fusion_weights":out["weights"].detach().cpu().tolist()})
            print(f"epoch {epoch+1} val QWK {metrics['qwk']:.4f} recall {metrics['recall_by_grade']}",flush=True)
            print(np.array(metrics["confusion_matrix"]),flush=True)
        if world>1: dist.barrier()


if __name__ == "__main__":
    main()

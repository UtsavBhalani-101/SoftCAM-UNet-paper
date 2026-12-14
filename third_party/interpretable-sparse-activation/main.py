import os
import sys
import time
import random
import json
import inspect
from datetime import datetime

import torch
import torch.distributed as dist
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Subset

from utils.func import *
from train import train, evaluate
from utils.metrics import Estimator
from data.builder import generate_dataset
from modules.builder import generate_model


def main():
    # load conf and paths files
    args = parse_config()
    cfg, cfg_paths = load_config(args)   

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world_size > 1
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        cfg.base.device = torch.device('cuda', local_rank)
    else:
        cfg.base.device = torch.device('cpu')
    if distributed:
        backend = 'nccl' if cfg.base.device.type == 'cuda' else 'gloo'
        init_kwargs = {'backend': backend}
        if backend == 'nccl' and 'device_id' in inspect.signature(dist.init_process_group).parameters:
            init_kwargs['device_id'] = cfg.base.device
        dist.init_process_group(**init_kwargs)
    rank = dist.get_rank() if distributed else 0
    is_main = rank == 0
    if not is_main:
        sys.stdout = open(os.devnull, 'w')

    cfg.data_paths = data_path(cfg, cfg_paths)

    # Test
    if cfg.base.test:
        print('########## test')
        cfg.base.test = True
        cfg.base.sample = 30
        cfg.train.epochs = 3
    
    #''' 
    # create folder
    cfg.save_paths = load_save_paths(cfg)
    save_path = cfg.save_paths.model 
    log_path = cfg.save_paths.logger
    if is_main:
        print('distributed world size:', world_size)
        print('device', cfg.base.device)
        print('target effective batch size:', cfg.train.batch_size)
        print('per-GPU microbatch size:', getattr(cfg.train, 'micro_batch_size', cfg.train.batch_size))
        print('save path ', save_path)
        print('logs path', log_path)
    
    
    if is_main:
        if os.path.exists(save_path):
            warning = 'Save path {} exists.\nDo you want to overwrite it? (y/n)\n'.format(save_path)
            if not (args.overwrite or input(warning) == 'y'):
                raise SystemExit(0)
        else:
            os.makedirs(save_path)
        os.makedirs(log_path, exist_ok=True)
        copy_config(args.config, save_path)
        copy_config('./train.py', save_path)
    if distributed:
        dist.barrier()
    logger = SummaryWriter(log_path) if is_main else None
    wandb_run = None
    wandb_init_error = None
    if args.wandb and is_main:
        try:
            import wandb
        except ImportError as exc:
            wandb_init_error = 'wandb is not installed. Run: pip install wandb'
        if wandb_init_error is None:
            try:
                wandb_run = wandb.init(
                    project=args.wandb_project,
                    entity=args.wandb_entity,
                    name=args.wandb_run_name,
                    job_type='smoke' if args.smoke else 'train',
                    config={
                        'model': cfg.train.network,
                        'dataset': cfg.base.dataset,
                        'epochs': 1 if args.smoke else cfg.train.epochs,
                        'input_size': cfg.data.input_size,
                        'batch_size_global': cfg.train.batch_size,
                        'micro_batch_size_per_gpu': getattr(cfg.train, 'micro_batch_size', cfg.train.batch_size),
                        'gpus': world_size,
                        'seed': cfg.base.random_seed,
                        'amp': bool(getattr(cfg.train, 'amp', False)),
                        'pretrained': bool(cfg.train.pretrained),
                        'sparsity': bool(cfg.train.sparsity),
                        'config_path': os.path.abspath(args.config),
                        'run_dir': os.path.abspath(os.environ.get('MICCAI_SPARSE_RUN_DIR', save_path)),
                        'smoke': bool(args.smoke),
                    },
                )
            except Exception as exc:
                wandb_init_error = '{}: {}'.format(type(exc).__name__, exc)

    if distributed and args.wandb:
        init_status = [wandb_init_error]
        dist.broadcast_object_list(init_status, src=0)
        wandb_init_error = init_status[0]
    if wandb_init_error:
        if logger:
            logger.close()
        if distributed:
            dist.destroy_process_group()
        raise SystemExit('W&B initialization failed: {}'.format(wandb_init_error))

    #if (cfg.base.dataset == 'kaggle_1024'):
    #    cfg = create_split(cfg)
    
    # print configuration
    if args.print_config:
        print_config({
            'BASE CONFIG': cfg.base,
            'DATA CONFIG': cfg.data,
            'TRAIN CONFIG': cfg.train
        })
    else:
        print_msg('LOADING CONFIG FILE: {}'.format(args.config))
    #'''

    # train
    set_random_seed(cfg.base.random_seed)
    since = time.time()
    model = generate_model(cfg)
    train_dataset, test_dataset, val_dataset = generate_dataset(cfg)
    if args.smoke:
        cfg.train.epochs = 1
        train_dataset = _smoke_subset(train_dataset, min(200, len(train_dataset)), cfg.base.random_seed)
        val_dataset = _smoke_subset(val_dataset, min(128, len(val_dataset)), cfg.base.random_seed + 1)
        if is_main:
            print(f'Smoke subset: train={len(train_dataset)}, val={len(val_dataset)}, epochs=1')
    estimator = Estimator(cfg)
    #exit()
    #'''
    train(
        cfg=cfg,
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        estimator=estimator,
        logger=logger,
        wandb_run=wandb_run,
    )
    #'''

    ################## test ############
    ## Manual test 
    #save_path = './save_models'

    name = 'best_validation_weights'
    if cfg.data.binary: # only use for binary task to directly save the performance of the best model on the test set
        model_list = ['acc', 'auc', 'spec', 'sens', 'prec']
        model_name = ['Accuracy', 'AUC', 'Specificity', 'Sensitivity', 'Precision']
    else:
        model_list = ['acc', 'kappa'] #['acc'] 'loss'
        model_name = ['Accuracy', 'Kappa'] # ['Accuracy'] 'loss'
        
    final_validation = None
    for i in range(len(model_list)):
        print('========================================')
        print(f'This is the performance of the final model base on the best {model_name[i]}')
        checkpoint = os.path.join(save_path, f'{name}_{model_list[i]}.pt')
        result = evaluate(cfg, model, checkpoint, val_dataset, estimator, type_ds='validation')
        if not cfg.data.binary and model_list[i] == 'kappa':
            final_validation = result
            if is_main and result:
                metrics_path = os.path.join(os.path.dirname(save_path), 'aptos_validation_metrics.json')
                with open(metrics_path, 'w', encoding='utf-8') as handle:
                    json.dump(result, handle, indent=2, allow_nan=False)
                    handle.write('\n')
                auc = result['macro_auc']
                auc_text = 'null' if auc is None else '{:.6f}'.format(auc)
                print('FINAL: QWK={:.6f}, Acc={:.6f}, AUC={}'.format(
                    result['qwk'], result['accuracy'], auc_text
                ))
                figure_dir = os.path.join(os.path.dirname(save_path), 'figures')
                os.makedirs(figure_dir, exist_ok=True)
                matrix = np.asarray(result['confusion_matrix'])
                fig, ax = plt.subplots(figsize=(6, 5))
                image = ax.imshow(matrix, cmap='Blues')
                ax.set(
                    xlabel='Predicted grade', ylabel='True grade',
                    xticks=np.arange(cfg.data.num_classes), yticks=np.arange(cfg.data.num_classes),
                    title='APTOS validation confusion matrix (best QWK checkpoint)',
                )
                for row in range(matrix.shape[0]):
                    for col in range(matrix.shape[1]):
                        ax.text(col, row, str(matrix[row, col]), ha='center', va='center')
                fig.colorbar(image, ax=ax)
                fig.tight_layout()
                fig.savefig(os.path.join(figure_dir, 'validation_confusion_matrix.png'), dpi=160)
                plt.close(fig)
        
        print('')
        if test_dataset is not None:
            evaluate(cfg, model, checkpoint, test_dataset, estimator, type_ds='test')
            print('')

    time_elapsed = time.time() - since
    if is_main:
        print('Training and evaluation complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    if logger:
        logger.close()
    if wandb_run is not None:
        wandb_run.finish()
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def _smoke_subset(dataset, n_samples, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:n_samples].tolist()
    subset = Subset(dataset, indices)
    for name in ('classes', 'targets', 'imgs'):
        if hasattr(dataset, name):
            values = getattr(dataset, name)
            setattr(subset, name, [values[i] for i in indices] if name != 'classes' else values)
    return subset

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Chen's Unet (SegRDNet) RSNA Intracranial Hemorrhage Training Script
Single-file entry point for multi-label (6-class) ICH classification.
Fork of train_aptos.py with the APTOS-specific parts swapped; the
architecture (models/model_segrdnet.py) is untouched:

  - ICHDataset: parquet/csv metadata, one binary label per hemorrhage
    subtype, patient-level (StudyInstanceUID) train/val split with a fixed
    seed, optional class-balanced training subset (all positives + sampled
    negatives).
  - Loss: BCEWithLogitsLoss (multi-label; CE is invalid here), with
    per-class pos_weight to counter the severe class imbalance.
  - Metrics: per-class + macro AUROC and F1 (QWK is meaningless for
    multi-label data).
  - --consistency {on,off}: cross-scale MSE consistency term (paper Eq. 7).
    Deep supervision (Eq. 6) is always on. When off, the MSE value is still
    computed and reported as a monitor-only metric, exactly like the
    disabled state in train_aptos.py.

Column names of the metadata file are CLI-configurable; see
--label-columns / --img-id-column / --img-name-column / --patient-column.
"""
import os
import warnings

# Suppress CUDA driver warnings BEFORE importing torch
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# Quiet the huggingface_hub "unauthenticated requests" notice (logger-based, read at import)
os.environ['HF_HUB_VERBOSITY'] = 'error'

# Silence known import-time noise before models/timm load:
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning, message=r'.*Overwriting rdnet_.*')
warnings.filterwarnings('ignore', category=UserWarning, message=r'.*torch.utils.tensorboard.*')

import sys
import time
import random
import argparse
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from contextlib import suppress
from functools import partial
from sklearn.metrics import roc_auc_score, f1_score


import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as NativeDDP
from torch.utils.data import Dataset, DataLoader, Subset, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

import torchvision.transforms as T
from PIL import Image

# =============================================================================
# IMPORT EXISTING CHEN'S UNET MODEL CODE
# =============================================================================
from models.model_segrdnet import SegRDNet

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# =============================================================================
# ICH DATASET
# =============================================================================
DEFAULT_LABEL_COLUMNS = ['epidural', 'intraparenchymal', 'intraventricular',
                         'subarachnoid', 'subdural', 'any']
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.dcm')


def read_metadata(path):
    """Read a metadata table by extension (parquet or csv)."""
    if path.lower().endswith('.parquet'):
        return pd.read_parquet(path)
    return pd.read_csv(path)


class ICHDataset(Dataset):
    """Multi-label ICH dataset driven by a metadata dataframe.

    Expects one row per image; label columns are 0/1 integers, one per
    hemorrhage subtype. The image filename is taken from `img_name_column`
    when provided, otherwise built as `<img_id_column><ext>` with the first
    existing extension among IMG_EXTS (cached per id).
    """

    def __init__(self, df, img_dir, label_columns, img_id_column='ID',
                 img_name_column=None, img_ext='png', transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.label_columns = list(label_columns)
        self.img_id_column = img_id_column
        self.img_name_column = img_name_column
        self.img_ext = img_ext if img_ext.startswith('.') else '.' + img_ext
        self.transform = transform
        self._path_cache = {}

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, img_id):
        if img_id in self._path_cache:
            return self._path_cache[img_id]
        if self.img_name_column is not None:
            path = os.path.join(self.img_dir, str(img_id))
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Metadata image not found: {path}')
        else:
            preferred = os.path.join(self.img_dir, f'{img_id}{self.img_ext}')
            if os.path.isfile(preferred):
                path = preferred
            else:
                path = None
                for ext in IMG_EXTS:
                    candidate = os.path.join(self.img_dir, f'{img_id}{ext}')
                    if os.path.isfile(candidate):
                        path = candidate
                        break
                if path is None:
                    raise FileNotFoundError(
                        f'No image for id {img_id} in {self.img_dir} '
                        f'(tried {self.img_ext} and {IMG_EXTS})')
        self._path_cache[img_id] = path
        return path

    def _load_image(self, path):
        if path.lower().endswith('.dcm'):
            import pydicom
            arr = pydicom.dcmread(path).pixel_array.astype(np.float32)
            # 1st-99th percentile windowing to [0, 1], then replicate to RGB
            lo, hi = np.percentile(arr, [1, 99])
            arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            return Image.fromarray((arr * 255).astype(np.uint8)).convert('RGB')
        return Image.open(path).convert('RGB')

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row[self.img_name_column] if self.img_name_column is not None \
            else row[self.img_id_column]
        image = self._load_image(self._resolve_path(img_id))
        if self.transform:
            image = self.transform(image)
        labels = torch.tensor(
            [float(row[c]) for c in self.label_columns], dtype=torch.float32)
        return image, labels


def get_transforms(img_size=512, mode='train'):
    """CT slices are grayscale; images are replicated to 3 channels.

    Normalization uses mean/std 0.5 (Chen's ICH pipeline), not ImageNet
    stats: windowed CT intensity is roughly uniform in [0, 1].
    """
    normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    if mode == 'train':
        return T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(degrees=15),
            T.RandomAffine(degrees=(-15, 15), translate=(0.05, 0.05), scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.Resize((img_size, img_size), antialias=False),
            T.ToTensor(),
            normalize,
        ])
    else:
        return T.Compose([
            T.Resize((img_size, img_size), antialias=False),
            T.ToTensor(),
            normalize,
        ])


# =============================================================================
# SPLIT & SAMPLING (seeded; identical across all runs sharing --seed)
# =============================================================================
def patient_level_split(df, patient_column, val_fraction, seed):
    """Split rows by patient so no study straddles train/val."""
    patients = sorted(df[patient_column].astype(str).unique())
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(patients))
    n_val = max(1, int(round(val_fraction * len(patients))))
    val_patients = set(patients[i] for i in perm[:n_val])
    is_val = df[patient_column].astype(str).isin(val_patients)
    return df[~is_val].copy(), df[is_val].copy(), len(patients), n_val


def sample_training_subset(df, label_columns, max_samples, seed):
    """Cap the training rows: keep every positive ('any') slice, seed-sample
    negatives down to the cap. Keeps the positive share far above the raw
    ~8% of RSNA without distorting the multi-label distribution."""
    if max_samples is None or len(df) <= max_samples:
        return df
    pos_mask = df[label_columns].max(axis=1) > 0
    positives = df[pos_mask]
    negatives = df[~pos_mask]
    n_neg = max(0, max_samples - len(positives))
    if n_neg < len(negatives):
        rng = np.random.RandomState(seed)
        keep = rng.permutation(len(negatives))[:n_neg]
        negatives = negatives.iloc[np.sort(keep)]
    out = pd.concat([positives, negatives])
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def report_label_composition(df, label_columns, tag):
    counts = df[label_columns].sum().astype(int)
    pos_any = int((df[label_columns].max(axis=1) > 0).sum())
    print(f'  {tag}: {len(df)} rows, positive-per-label: '
          f'{dict(zip(label_columns, counts.tolist()))}, any-positive: {pos_any}')


# =============================================================================
# METRICS (multi-label)
# =============================================================================
def compute_all_metrics(probs, targets, label_names):
    """Per-class + macro AUROC, thresholded F1/accuracy for multi-label data.

    probs and targets are (N, num_classes) tensors; probs are sigmoid
    outputs, NOT softmax (each label is an independent binary problem).
    Classes with no positives (or no negatives) in the split get NaN AUROC,
    excluded from the macro average.
    """
    probs_np = probs.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()
    n_classes = targets_np.shape[1]

    aucs = []
    for c in range(n_classes):
        col = targets_np[:, c]
        if col.sum() == 0 or col.sum() == len(col):
            aucs.append(float('nan'))
        else:
            aucs.append(float(roc_auc_score(col, probs_np[:, c])))
    auc_macro = float(np.nanmean(aucs)) if n_classes else float('nan')

    preds_np = (probs_np >= 0.5).astype(np.int64)
    f1_per_class = f1_score(targets_np, preds_np, average=None,
                            labels=list(range(n_classes)), zero_division=0)
    f1_macro = float(np.mean(f1_per_class)) if n_classes else float('nan')

    return {
        'accuracy': float((preds_np == targets_np).mean()),          # per-label accuracy
        'accuracy_sample': float((preds_np == targets_np).all(axis=1).mean()),
        'auc_per_class': np.array(aucs),
        'auc_macro': auc_macro,
        'f1_per_class': f1_per_class,
        'f1_macro': f1_macro,
        'pred_labels': preds_np,
        'targets': targets_np,
        'pos_counts': targets_np.sum(axis=0).astype(np.int64),
        'label_names': list(label_names),
    }


# =============================================================================
# TRAINING & VALIDATION
# =============================================================================
def train_one_epoch(epoch, model, loader, optimizer, loss_fn, cfg, device,
                    lr_scheduler=None, amp_autocast=suppress, loss_scaler=None):

    all_predictions = []
    all_targets = []
    losses_m = 0.0
    ce_losses_m = 0.0
    ds_losses_m = 0.0
    mse_losses_m = 0.0
    num_batches = 0

    model.train()
    optimizer.zero_grad()

    grad_accum_steps = getattr(cfg, 'grad_accum_steps', 1)
    consistency_on = getattr(cfg, 'consistency', 'off') == 'on'

    for batch_idx, (input, target) in enumerate(loader):
        input = input.to(device)
        target = target.to(device)

        with amp_autocast():
            # Paper stage-2 objective (train_scripts/train_stage_2.py),
            # BCE variant: weighted BCE on the final logits plus deep
            # supervision on all four decoder scales, plus weighted
            # cross-scale MSE consistency over the evidence maps when
            # --consistency on. Weights: --ce-weight, --ds-alpha, --mse-beta.
            output, mse_list, l_list = model(input, eval_mode=False)
            ce_loss = loss_fn(output, target)
            ds_weights = cfg.ds_weights
            mse_weights = cfg.mse_weights
            loss = cfg.ce_weight * ce_loss \
                + sum(w * loss_fn(l, target) for w, l in zip(ds_weights, l_list))
            if consistency_on:
                loss = loss + sum(w * m for w, m in zip(mse_weights, mse_list))
            mse_losses = torch.stack([w * m for w, m in zip(mse_weights, mse_list)]).sum()
            ds_losses = torch.stack([w * loss_fn(l, target) for w, l in zip(ds_weights, l_list)]).sum()

        ce_losses_m += ce_loss.item()
        ds_losses_m += float(ds_losses)
        mse_losses_m += float(mse_losses)

        # Scale loss for gradient accumulation
        loss = loss / grad_accum_steps

        # Backward
        if loss_scaler is not None:
            loss_scaler.scale(loss).backward()
        else:
            loss.backward()

        # Step optimizer only every grad_accum_steps
        if (batch_idx + 1) % grad_accum_steps == 0:
            if loss_scaler is not None:
                if cfg.grad_clip:
                    loss_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                loss_scaler.step(optimizer)
                loss_scaler.update()
            else:
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
            optimizer.zero_grad()

        # Use unscaled loss for logging
        losses_m += loss.item() * grad_accum_steps
        num_batches += 1
        all_predictions.append(torch.sigmoid(output.detach()))
        all_targets.append(target.detach())

        if batch_idx % cfg.log_interval == 0 and getattr(cfg, 'is_main', True):
            print(f'Epoch {epoch} [{batch_idx}/{len(loader)}] Loss: {loss.item() * grad_accum_steps:.4f}')

    # Handle remaining gradients
    if (len(loader) % grad_accum_steps) != 0:
        if loss_scaler is not None:
            if cfg.grad_clip:
                loss_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            loss_scaler.step(optimizer)
            loss_scaler.update()
        else:
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        optimizer.zero_grad()

    avg_loss = losses_m / max(1, num_batches)
    p_test = torch.cat(all_predictions, dim=0)
    y_test = torch.cat(all_targets, dim=0)

    metrics = global_metrics(p_test, y_test, cfg)
    if dist.is_available() and dist.is_initialized():
        loss_t = torch.tensor([avg_loss], device=p_test.device)
        dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
        avg_loss = loss_t.item()
    metrics['loss'] = avg_loss

    if getattr(cfg, 'is_main', True):
        nb = max(1, num_batches)
        terms = [f'ce={ce_losses_m / nb:.4f}']
        if num_batches and ds_losses_m:
            terms.append(f'deep-sup={ds_losses_m / nb:.4f}')
            tag = ' [optimized]' if consistency_on else ' [monitor-only]'
            terms.append(f'mse={mse_losses_m / nb:.4f}{tag}')
        print(f"  Train: Loss={metrics['loss']:.4f} ({', '.join(terms)}), "
              f"AUC={metrics['auc_macro']:.4f}, F1={metrics['f1_macro']:.4f}, "
              f"LabelAcc={metrics['accuracy']:.4f}")

    if lr_scheduler is not None and not isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        lr_scheduler.step()

    return metrics


def validate(model, loader, loss_fn, cfg, device, amp_autocast=suppress):
    losses_m = 0.0
    all_predictions = []
    all_targets = []
    num_batches = 0

    model.eval()
    with torch.no_grad():
        for input, target in loader:
            input = input.to(device)
            target = target.to(device)

            with amp_autocast():
                output = model(input)
                loss = loss_fn(output, target)

            losses_m += loss.item()
            num_batches += 1
            all_predictions.append(torch.sigmoid(output))
            all_targets.append(target)

    avg_loss = losses_m / max(1, num_batches)
    p_test = torch.cat(all_predictions, dim=0)
    y_test = torch.cat(all_targets, dim=0)

    metrics = global_metrics(p_test, y_test, cfg)
    if dist.is_available() and dist.is_initialized():
        loss_t = torch.tensor([avg_loss], device=p_test.device)
        dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
        avg_loss = loss_t.item()
    metrics['loss'] = avg_loss

    if getattr(cfg, 'is_main', True):
        names = metrics['label_names']
        print(f"  Valid: Loss={metrics['loss']:.4f}, AUC={metrics['auc_macro']:.4f}, "
              f"F1={metrics['f1_macro']:.4f}, LabelAcc={metrics['accuracy']:.4f}, "
              f"SampleAcc={metrics['accuracy_sample']:.4f}")
        auc_txt = ', '.join(f'{n}={a:.3f}' for n, a in zip(names, metrics['auc_per_class']))
        f1_txt = ', '.join(f'{n}={f:.3f}' for n, f in zip(names, metrics['f1_per_class']))
        print(f'  AUC per class: {auc_txt}')
        print(f'  F1 per class:  {f1_txt}')
        if cfg.smoke or cfg.tiny_overfit:
            pred_counts = metrics['pred_labels'].sum(axis=0)
            for i, n in enumerate(names):
                print(f'  {n}: gt-positive {metrics["pos_counts"][i]}, predicted-positive {pred_counts[i]}')

    return metrics


# =============================================================================
# DEBUG MODES & WEIGHT STATUS
# =============================================================================
def pretrained_weights_status(base_model, num_classes):
    """Verify the timm rdnet_tiny backbone actually carries ImageNet weights."""
    status = f'Pretrained backbone: timm rdnet_tiny (pretrained=True)'
    try:
        from models.rdnet import rdnet_tiny
        scratch = rdnet_tiny(pretrained=False, num_classes=num_classes)
        w_scratch = next(iter(scratch.state_dict().values())).detach().cpu()
        w_model = next(iter(base_model.model.state_dict().values())).detach().cpu()
        status += ': ImageNet weights loaded' if not torch.equal(w_scratch, w_model) \
            else ': weights match a from-scratch init (pretrained weights may NOT have loaded)'
    except Exception as exc:
        status += f': could not verify ({exc})'
    return status


def tiny_overfit(cfg, model, optimizer, loss_fn, amp_autocast=suppress, loss_scaler=None):
    """Overfit 64 val-transform images for cfg.tiny_overfit_steps; report loss/accuracy.

    Multi-label verdict is loss-based: memorizing 64 fixed slices drives the
    BCE close to 0 and per-label accuracy high; a collapsed model sits at the
    entropy of the label distribution.
    """
    total_steps = max(1, int(getattr(cfg, 'tiny_overfit_steps', 50)))
    df = read_metadata(os.path.join(cfg.data_dir, cfg.metadata_file))
    img_root = os.path.join(cfg.data_dir, cfg.img_dir)
    # The first metadata rows may reference images that are not on disk
    # (partial image folders); overfit the first 64 rows that DO exist.
    df = filter_missing_images(df, img_root, cfg.img_id_column,
                               cfg.img_name_column, cfg.img_ext)
    df = df.head(64)
    dataset = ICHDataset(df, img_root,
                         label_columns=cfg.label_columns,
                         img_id_column=cfg.img_id_column,
                         img_name_column=cfg.img_name_column,
                         img_ext=cfg.img_ext,
                         transform=get_transforms(cfg.img_size, 'val'))
    n = min(64, len(dataset))
    loader = DataLoader(
        Subset(dataset, list(range(n))),
        batch_size=min(cfg.batch_size, n),
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    subset_labels = np.stack([dataset[i][1].numpy() for i in range(n)])
    print(f'Tiny-overfit: {n} images (val transforms), {total_steps} optimizer steps')
    print(f'  label distribution of those {n} images: '
          f'{dict(zip(cfg.label_columns, subset_labels.sum(axis=0).astype(int).tolist()))}')

    # Same rationale as the APTOS trainer: the training lr is too small to
    # collapse the loss in a handful of steps on this fresh 4-decoder stack.
    overfit_lr = max(cfg.lr, 1e-3)
    for group in optimizer.param_groups:
        group['lr'] = overfit_lr
    print(f'  tiny-overfit LR override: {cfg.lr} -> {overfit_lr}')
    model.train()
    steps, correct, seen, running_loss = 0, 0, 0, 0.0
    w_correct, w_seen, w_loss, w_steps = 0, 0, 0.0, 0
    while steps < total_steps:
        for input, target in loader:
            if steps >= total_steps:
                break
            input = input.to(cfg.device)
            target = target.to(cfg.device)
            optimizer.zero_grad()
            with amp_autocast():
                output = model(input)
                loss = loss_fn(output, target)
            if loss_scaler is not None:
                loss_scaler.scale(loss).backward()
                if cfg.grad_clip:
                    loss_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                loss_scaler.step(optimizer)
                loss_scaler.update()
            else:
                loss.backward()
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
            pred = (torch.sigmoid(output) >= 0.5).float()
            correct += (pred == target).sum().item()
            seen += target.numel()
            running_loss += loss.item()
            w_correct += (pred == target).sum().item()
            w_seen += target.numel()
            w_loss += loss.item()
            w_steps += 1
            steps += 1
            if steps % 10 == 0:
                print(f'  step {steps:02d}/{total_steps} | last-10-steps loss {w_loss / max(1, w_steps):.3f} '
                      f'| label-acc {w_correct / max(1, w_seen):.3f}')
                w_correct, w_seen, w_loss, w_steps = 0, 0, 0.0, 0

    print(f'tiny-overfit label accuracy over all {total_steps} steps: '
          f'{correct / max(1, seen):.4f} (mean loss {running_loss / max(1, steps):.4f})')

    # Eval-mode pass on the same images: the actual "can the model memorize" number
    model.eval()
    eval_correct, eval_seen, eval_loss = 0, 0, 0.0
    with torch.no_grad():
        for input, target in loader:
            input = input.to(cfg.device)
            target = target.to(cfg.device)
            with amp_autocast():
                output = model(input)
            eval_loss += loss_fn(output, target).item() * target.size(0)
            pred = (torch.sigmoid(output) >= 0.5).float()
            eval_correct += (pred == target).sum().item()
            eval_seen += target.numel()
    eval_acc = eval_correct / max(1, eval_seen)
    print(f'tiny-overfit eval (train mode off) on the same {n} imgs: '
          f'label-acc {eval_acc:.4f}, loss {eval_loss / max(1, eval_seen):.4f}')

    if eval_loss / max(1, eval_seen) <= 0.05 and eval_acc >= 0.95:
        print('  tiny-overfit verdict: PASS — the model memorized the subset; '
              'loss/gradients/pipeline are sound.')
    else:
        print(f'  tiny-overfit verdict: INCONCLUSIVE — loss {eval_loss / max(1, eval_seen):.4f} '
              f'has not collapsed yet; rerun with --tiny-overfit-steps {max(250, total_steps * 3)} '
              f'before concluding anything.')


# =============================================================================
# CONFIG CLASS
# =============================================================================
class Config:
    def __init__(self, args):
        # One process per GPU (DDP via torchrun); plain launch = single process
        self.rank, self.world_size, self.device = init_distributed()
        self.is_main = self.rank == 0
        self.num_gpus = self.world_size if self.device.type == 'cuda' else 0

        # Data paths
        self.data_dir = args.data_dir
        self.metadata_file = args.metadata_file
        self.img_dir = args.img_dir
        self.val_img_dir = args.val_img_dir or args.img_dir
        self.img_id_column = args.img_id_column
        self.img_name_column = args.img_name_column
        self.img_ext = args.img_ext
        self.patient_column = args.patient_column
        self.split_column = args.split_column
        self.train_split = args.train_split
        self.val_split = args.val_split
        self.val_fraction = args.val_fraction
        self.max_train_samples = args.max_train_samples
        self.filter_missing = not args.no_filter_missing
        self.img_size = args.img_size

        # Labels / loss
        self.label_columns = [c.strip() for c in args.label_columns.split(',') if c.strip()]
        self.num_classes = len(self.label_columns)
        self.pos_weight = not args.no_pos_weight
        self.pos_weight_cap = args.pos_weight_cap

        # Per-GPU batch size: SegRDNet hooks prevent DataParallel; cap per-step
        # batch at 8 for 512x512 on T4 16GB and compensate with gradient
        # accumulation across the fleet.
        self.batch_size = min(args.batch_size, 8)
        self.val_batch_size = min(args.val_batch_size, 16)

        self.grad_accum_steps = max(1, round(args.batch_size / (self.batch_size * self.world_size)))
        self.num_workers = args.workers
        self.persistent_workers = True if args.workers > 0 else False
        self.pooling = getattr(args, 'pooling', 'lse')

        # Model (fixed: SegRDNet with RDNet Tiny backbone)
        self.epochs = args.epochs
        self.lr = args.lr
        self.weight_decay = args.weight_decay
        self.optimizer = args.optimizer
        self.scheduler = args.scheduler
        self.grad_clip = args.grad_clip
        self.log_interval = args.log_interval

        # Objective
        self.consistency = args.consistency
        self.ce_weight = args.ce_weight
        self.ds_weights = args.ds_weights
        self.mse_weights = args.mse_weights
        self.encoder_checkpoint = args.encoder_checkpoint

        # AMP
        self.amp = args.amp
        self.amp_dtype = args.amp_dtype

        # Debug / sanity modes
        self.smoke = getattr(args, 'smoke', False)
        self.tiny_overfit = getattr(args, 'tiny_overfit', False)
        self.tiny_overfit_steps = getattr(args, 'tiny_overfit_steps', 50)
        self.save_checkpoints = not getattr(args, 'no_checkpoint', False)

        # Output
        self.save_path = args.output


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_save_paths(cfg):
    save_path = os.path.join(cfg.save_path, 'segrdnet', datetime.now().strftime("%Y%m%d-%H%M%S"))
    return save_path


# =============================================================================
# WANDB & CHECKPOINT HELPERS
# =============================================================================
def _unwrap_model(model):
    """Return the underlying module for DDP/DataParallel wrappers."""
    if isinstance(model, (NativeDDP, nn.DataParallel)):
        return model.module
    return model


def init_distributed():
    """Initialize one process per GPU (launched via torchrun / torch.distributed.run)."""
    if dist.is_available() and not dist.is_initialized() and 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend='nccl')
        else:
            dist.init_process_group(backend='gloo')
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))) if torch.cuda.is_available() \
            else torch.device('cpu')
        name = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'
        print(f"[rank {rank}/{world_size}] using {device} ({name}); "
              f"visible cuda devices: {torch.cuda.device_count()}", flush=True)
    else:
        rank, world_size = 0, 1
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return rank, world_size, device


def gather_tensor(tensor, pad_value=-1.0):
    """All-gather variable-sized tensors (padded) and concatenate; identical result on every rank.

    Float label tensors are padded with pad_value (-1), which is not a valid
    label; global_metrics masks padded rows out.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    world_size = dist.get_world_size()
    if world_size == 1:
        return tensor
    local_n = torch.tensor([tensor.shape[0]], device=tensor.device)
    sizes = [torch.zeros_like(local_n) for _ in range(world_size)]
    dist.all_gather(sizes, local_n)
    max_n = int(max(s.item() for s in sizes))
    if max_n > tensor.shape[0]:
        pad = tensor.new_full((max_n - tensor.shape[0], *tensor.shape[1:]), pad_value)
        tensor = torch.cat([tensor, pad], dim=0)
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous())
    return torch.cat(gathered, dim=0)


def global_metrics(p_test, y_test, cfg):
    """Concatenate local predictions/targets across ranks and compute dataset-wide metrics."""
    y_test = gather_tensor(y_test, pad_value=-1.0)
    p_test = gather_tensor(p_test, pad_value=0.0)
    valid = (y_test > -0.5).all(dim=1)  # padded rows carry -1 labels
    y_test = y_test[valid]
    p_test = p_test[valid[:p_test.shape[0]]]
    return compute_all_metrics(p_test, y_test, cfg.label_columns)


def init_wandb(args, resume_state=None):
    """Start a wandb run when --wandb is set; on resume, continue the same run id."""
    if not args.wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise SystemExit('--wandb requires the wandb package: pip install wandb') from exc
    run_id = resume_state.get('wandb_run_id') if resume_state else None
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        config=vars(args),
        id=run_id,
        resume='must' if run_id else None,
    )
    return run


def wandb_log_epoch(run, epoch, lr, secs, train_loss, val_loss, train_metrics, val_metrics, label_names):
    if run is None:
        return
    import wandb
    n_classes = len(label_names)
    pred_counts = val_metrics['pred_labels'].sum(axis=0)
    payload = {
        'epoch': epoch,
        'lr': lr,
        'epoch_time_s': secs,
        'loss/train_bce': train_loss,
        'loss/val_bce': val_loss,
        'train_eval/auc_macro': train_metrics['auc_macro'],
        'train_eval/f1_macro': train_metrics['f1_macro'],
        'val/auc_macro': val_metrics['auc_macro'],
        'val/f1_macro': val_metrics['f1_macro'],
        'val/loss': val_metrics['loss'],
        'val/label_acc': val_metrics['accuracy'],
        'val/sample_acc': val_metrics['accuracy_sample'],
    }
    for i, name in enumerate(label_names):
        payload[f'val/auc_{name}'] = float(val_metrics['auc_per_class'][i])
        payload[f'val/f1_{name}'] = float(val_metrics['f1_per_class'][i])
        payload[f'val/pred_positive_{name}'] = int(pred_counts[i])
    run.log(payload, step=epoch)


def save_checkpoint(ckpt_path, args, model, optimizer, scheduler, epoch,
                    best_metric, best_epoch, wandb_run_id=None):
    """Atomically save everything needed to resume as if the run never stopped."""
    model_to_use = _unwrap_model(model)
    state = {
        'epoch': epoch,  # last completed epoch
        'model': model_to_use.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler is not None else None,
        'best_metric': best_metric,
        'best_epoch': best_epoch,
        'wandb_run_id': wandb_run_id,
        'config': {
            'model': 'SegRDNet', 'pooling': args.pooling, 'num_classes': args.num_classes,
            'img_size': args.img_size, 'optimizer': args.optimizer, 'lr': args.lr,
            'weight_decay': args.weight_decay, 'scheduler_name': args.scheduler,
            'sched_step_size': args.sched_step_size, 'sched_gamma': args.sched_gamma,
            'batch_size': args.batch_size, 'consistency': args.consistency,
            'ce_weight': args.ce_weight, 'ds_weights': list(args.ds_weights),
            'mse_weights': list(args.mse_weights), 'encoder_checkpoint': args.encoder_checkpoint,
            'label_columns': args.label_columns, 'seed': args.seed,
        },
        'rng': {
            'torch': torch.get_rng_state(),
            'numpy': np.random.get_state(),
            'python': random.getstate(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    tmp_path = ckpt_path + '.tmp'
    torch.save(state, tmp_path)
    os.replace(tmp_path, ckpt_path)
    return ckpt_path


def load_checkpoint(path, model, optimizer, scheduler, device):
    """Restore model/optimizer/scheduler and RNG states; returns the raw state dict."""
    model_to_use = _unwrap_model(model)
    state = torch.load(path, map_location='cpu', weights_only=False)
    model_to_use.load_state_dict(state['model'])
    model_to_use.to(device)
    if optimizer is not None and state.get('optimizer'):
        optimizer.load_state_dict(state['optimizer'])
    if scheduler is not None and state.get('scheduler'):
        scheduler.load_state_dict(state['scheduler'])
    rng = state.get('rng') or {}
    if rng.get('torch') is not None:
        torch.set_rng_state(rng['torch'])
    if rng.get('numpy') is not None:
        np.random.set_state(rng['numpy'])
    if rng.get('python') is not None:
        random.setstate(rng['python'])
    if rng.get('cuda') is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(rng['cuda'])
        except Exception as exc:
            print(f'Warning: could not restore CUDA RNG state: {exc}')
    return state


# =============================================================================
# MAIN
# =============================================================================
def parse_weight_list(raw: str, count: int, name: str) -> tuple:
    """Parse a comma-separated non-negative weight tuple (deep supervision / MSE)."""
    try:
        values = tuple(float(v) for v in raw.split(',') if v.strip())
    except ValueError as exc:
        raise SystemExit(f'--{name} must be comma-separated numbers, got {raw!r}') from exc
    if len(values) != count or any(v < 0 for v in values):
        raise SystemExit(f'--{name} needs {count} non-negative weights, got {values}')
    return values


def parse_args():
    parser = argparse.ArgumentParser(description="Chen's Unet (SegRDNet) RSNA ICH Training")

    # Data paths (defaults match sample_95k.parquet from the RSNA ICH prep)
    # Portability-only change: accept a caller path or MICCAI_RSNA_ICH_DATA_ROOT.
    parser.add_argument('--data-dir', default=os.environ.get('MICCAI_RSNA_ICH_DATA_ROOT'), type=str)
    parser.add_argument('--metadata-file', default='sample_95k.parquet', type=str,
                        help='Metadata table (parquet or csv), one row per image')
    parser.add_argument('--img-dir', default='images', type=str)
    parser.add_argument('--val-img-dir', default=None, type=str,
                        help='Image folder for the validation split (default: same as --img-dir)')
    parser.add_argument('--img-id-column', default='image_id', type=str,
                        help='Column holding the image id (filename stem)')
    parser.add_argument('--img-name-column', default=None, type=str,
                        help='Optional column holding the full image filename (overrides --img-id-column)')
    parser.add_argument('--img-ext', default='png', type=str,
                        help='Preferred image extension (others tried automatically)')
    parser.add_argument('--patient-column', default='patient', type=str,
                        help='Column defining a patient/study (used by the fallback split and its integrity check)')
    parser.add_argument('--split-column', default='split', type=str,
                        help='Column with precomputed split labels; fall back to a seeded patient-level '
                             'split when the column is absent')
    parser.add_argument('--train-split', default='train', type=str)
    parser.add_argument('--val-split', default='val', type=str)
    parser.add_argument('--val-fraction', default=0.1, type=float,
                        help='Val fraction for the fallback split (unused when --split-column exists)')
    parser.add_argument('--max-train-samples', default=None, type=int,
                        help='Cap training rows: all positives + seeded-sampled negatives')
    parser.add_argument('--no-filter-missing', action='store_true', default=False,
                        help='Fail on missing image files instead of dropping those rows')

    # Labels / loss
    parser.add_argument('--label-columns', default=','.join(DEFAULT_LABEL_COLUMNS), type=str,
                        help='Comma-separated 0/1 label column names, in model output order')
    parser.add_argument('--no-pos-weight', action='store_true', default=False,
                        help='Disable per-class pos_weight in the BCE loss')
    parser.add_argument('--pos-weight-cap', default=50.0, type=float,
                        help='Upper clamp for per-class pos_weight (imbalance guard)')

    # Model
    parser.add_argument('--num-classes', default=None, type=int,
                        help='Defaults to the number of --label-columns (ignored; kept for CLI symmetry)')
    parser.add_argument('--pooling', default='lse', choices=['lse', 'avg'], type=str,
                        help='Spatial pooling of the evidence maps: lse (original) or avg')

    # Training
    parser.add_argument('--epochs', default=20, type=int)
    parser.add_argument('--batch-size', default=32, type=int, help='Target effective batch size')
    parser.add_argument('--val-batch-size', default=32, type=int)
    parser.add_argument('--workers', default=4, type=int)
    parser.add_argument('--img-size', default=512, type=int)

    # Optimizer (kept identical to the APTOS recipe)
    parser.add_argument('--optimizer', default='adamw', type=str, choices=['adamw', 'sgd'])
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--weight-decay', default=1e-4, type=float)
    parser.add_argument('--scheduler', default='cosine', type=str, choices=['cosine', 'step', 'plateau'])
    parser.add_argument('--sched-step-size', default=None, type=int,
                        help='StepLR step size in epochs (default: epochs // 3)')
    parser.add_argument('--sched-gamma', default=0.1, type=float,
                        help='StepLR multiplicative decay')

    # Regularization
    parser.add_argument('--grad-clip', default=1.0, type=float)

    # Objective
    parser.add_argument('--consistency', default='off', choices=['on', 'off'], type=str,
                        help='Cross-scale MSE consistency term (paper Eq. 7); deep supervision is always on')

    # Objective weights (paper Appendix C: alpha = 2, 0.5, 0.25, 0.125;
    # beta = 0.5, 0.25, 0.125). Defaults reproduce this repo's original recipe.
    parser.add_argument('--ce-weight', default=1.0, type=float,
                        help='Weight of the main BCE on the final decoder output')
    parser.add_argument('--ds-alpha', default='0.5,0.25,0.125,0.0625', type=str,
                        help='Deep-supervision weights for l_out_3,l_out_2,l_out_1,l_out_0 '
                             '(alpha, 4 values; 0 disables a scale term)')
    parser.add_argument('--mse-beta', default='0.5,0.25,0.125', type=str,
                        help='Cross-scale MSE consistency weights (beta, 3 values)')
    parser.add_argument('--paper-hparams', action='store_true',
                        help='Chen & Kuo defaults: SGD + step scheduler, ce weight 2, alpha 0.5/0.25/0.125, '
                             'beta 0.5/0.25/0.125, consistency on. Explicit flags override it.')

    # Stage-1 (RSNA classification pretraining of the rdnet_tiny backbone)
    parser.add_argument('--encoder-checkpoint', default=None, type=str,
                        help='Stage-1 checkpoint for the rdnet_tiny backbone (timm saver or raw state dict)')

    # System
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--output', default='results/segrdnet_ich', type=str)
    parser.add_argument('--log-interval', default=20, type=int)
    parser.add_argument('--amp', action='store_true', default=True)
    parser.add_argument('--no-amp', dest='amp', action='store_false')
    parser.add_argument('--amp-dtype', default='float16', type=str)

    # wandb / resume
    parser.add_argument('--wandb', action='store_true', help='Log per-epoch metrics to Weights & Biases')
    parser.add_argument('--no-checkpoint', action='store_true', default=False,
                        help='Do not write the rolling checkpoint.pt (wandb + best_model.pth only)')
    parser.add_argument('--wandb-project', default='MICCAI', type=str)
    parser.add_argument('--wandb-entity', default=None, type=str)
    parser.add_argument('--wandb-run-name', default=None, type=str)
    parser.add_argument('--resume', default=None, type=str,
                        help='Resume from a checkpoint: path to checkpoint.pt or its directory')

    # Debug / sanity modes
    parser.add_argument('--smoke', action='store_true', help='Train on 200 images, cap epochs at 2')
    parser.add_argument('--tiny-overfit', action='store_true',
                        help='Overfit 64 val-transform images for N optimizer steps; prints label accuracy')
    parser.add_argument('--tiny-overfit-steps', default=50, type=int,
                        help='Optimizer steps for --tiny-overfit (50 default; use 200+ for this 58M-param model)')

    args = parser.parse_args()
    if not args.data_dir:
        parser.error('Set MICCAI_RSNA_ICH_DATA_ROOT or pass --data-dir to the RSNA ICH data directory.')
    if args.smoke:
        args.epochs = min(args.epochs, 2)
    if args.paper_hparams:
        # Fill in only the flags the user did not set explicitly, so a single
        # --lr or --scheduler override still works on top of the paper recipe.
        provided = {token for token in sys.argv[1:] if token.startswith('--')}
        paper_defaults = {
            '--optimizer': ('optimizer', 'sgd'),
            '--scheduler': ('scheduler', 'step'),
            '--ce-weight': ('ce_weight', 2.0),
            # alpha = (2, 0.5, 0.25, 0.125) on (l_out_3, l_out_2, l_out_1, l_out_0):
            # the final scale's alpha is the --ce-weight term, so its deep-
            # supervision entry is 0 to avoid double-counting it.
            '--ds-alpha': ('ds_alpha', '0,0.5,0.25,0.125'),
            '--mse-beta': ('mse_beta', '0.5,0.25,0.125'),
            '--consistency': ('consistency', 'on'),
        }
        for flag, (attr, value) in paper_defaults.items():
            if flag not in provided:
                setattr(args, attr, value)
    args.ds_weights = parse_weight_list(args.ds_alpha, 4, 'ds-alpha')
    args.mse_weights = parse_weight_list(args.mse_beta, 3, 'mse-beta')
    return args


def split_integrity_report(df, patient_column, split_column):
    """Count patients/studies that straddle split labels (0 means leak-free)."""
    per_patient = df.groupby(patient_column)[split_column].nunique()
    return int((per_patient > 1).sum())


def filter_missing_images(df, img_dir, img_id_column, img_name_column, img_ext):
    """Drop rows whose image file does not exist (same extension fallback as ICHDataset).

    Keeps partial datasets (e.g. a partially downloaded image folder) runnable
    instead of crashing on the first missing file; every drop is reported.
    Directory contents are listed ONCE and membership checked in a set — one
    directory read instead of one stat call per row (slow on network mounts
    like /kaggle/input).
    """
    ids = (df[img_name_column] if img_name_column is not None else df[img_id_column]).astype(str)
    exts = (img_ext if img_ext.startswith('.') else '.' + img_ext,) + IMG_EXTS
    present = set(os.listdir(img_dir))
    if img_name_column is not None:
        have = ids.isin(present)
    else:
        have = ids.map(lambda i: any(i + e in present for e in exts))
    if have.all():
        return df
    kept = df[have].copy()
    missing = ids[~have].tolist()
    print(f'WARNING: {len(missing)} rows reference images that do not exist in {img_dir}; '
          f'they are DROPPED (dataset keeps {len(kept)}/{len(df)} rows). '
          f'First few missing: {missing[:5]}')
    return kept


def load_and_split_data(args, cfg):
    """Read metadata, validate the schema, resolve the train/val split, sample the subset.

    When the metadata carries a precomputed --split-column, it is used as-is
    (after a patient-level integrity check) so every run trains on exactly
    the same rows. Otherwise a seeded patient-level split is created.
    """
    metadata_path = os.path.join(cfg.data_dir, cfg.metadata_file)
    df = read_metadata(metadata_path)

    missing_labels = [c for c in cfg.label_columns if c not in df.columns]
    if missing_labels:
        raise SystemExit(
            f'Label columns {missing_labels} not found in {metadata_path}.\n'
            f'Available columns: {list(df.columns)}\n'
            f'Pass the right names via --label-columns "col1,col2,...".')
    for col, flag in [(cfg.img_id_column, '--img-id-column'),
                      (cfg.patient_column, '--patient-column')]:
        if col not in df.columns:
            raise SystemExit(
                f'Column "{col}" not found in {metadata_path} (set via {flag}).\n'
                f'Available columns: {list(df.columns)}')
    if cfg.img_name_column is not None and cfg.img_name_column not in df.columns:
        raise SystemExit(
            f'Column "{cfg.img_name_column}" not found in {metadata_path} (--img-name-column).\n'
            f'Available columns: {list(df.columns)}')

    if cfg.split_column and cfg.split_column in df.columns:
        train_df = df[df[cfg.split_column] == cfg.train_split].copy()
        val_df = df[df[cfg.split_column] == cfg.val_split].copy()
        if len(train_df) == 0 or len(val_df) == 0:
            raise SystemExit(
                f"Split column '{cfg.split_column}' has values {sorted(df[cfg.split_column].unique())}; "
                f"expected '{cfg.train_split}' and '{cfg.val_split}' (--train-split/--val-split).")
        leaks = split_integrity_report(df, cfg.patient_column, cfg.split_column)
        if leaks:
            print(f'WARNING: {leaks} patients appear in both splits of the precomputed '
                  f"'{cfg.split_column}' column — patient data leaks across the split!")
        else:
            print(f"Using the precomputed '{cfg.split_column}' column "
                  f"({cfg.train_split}={len(train_df)}, {cfg.val_split}={len(val_df)}); "
                  f'patient-level integrity: OK (no leaks)')
        print(f'NOTE: the split is fixed by the metadata; --seed affects augmentation/shuffling only.')
    else:
        if cfg.split_column:
            print(f"Split column '{cfg.split_column}' not found; falling back to a seeded "
                  f'patient-level split (val fraction {cfg.val_fraction}, seed {args.seed}).')
        train_df, val_df, n_patients, n_val_patients = patient_level_split(
            df, cfg.patient_column, cfg.val_fraction, args.seed)
        print(f'Patient-level split: {n_patients} studies total, '
              f'{n_val_patients} val studies ({cfg.val_fraction:.0%})')

    if cfg.smoke and len(train_df) > 200:
        rng = np.random.RandomState(args.seed)
        train_df = train_df.iloc[np.sort(rng.permutation(len(train_df))[:200])].copy()
        print('Smoke mode: training set capped at 200 images')

    train_df = sample_training_subset(train_df, cfg.label_columns, cfg.max_train_samples, args.seed)

    if cfg.filter_missing:
        img_root = os.path.join(cfg.data_dir, cfg.img_dir)
        train_df = filter_missing_images(train_df, img_root, cfg.img_id_column,
                                         cfg.img_name_column, cfg.img_ext)
        val_df = filter_missing_images(val_df, os.path.join(cfg.data_dir, cfg.val_img_dir),
                                       cfg.img_id_column, cfg.img_name_column, cfg.img_ext)

    report_label_composition(train_df, cfg.label_columns, 'train')
    report_label_composition(val_df, cfg.label_columns, 'val')
    return train_df, val_df


def load_stage1_encoder(model: SegRDNet, checkpoint: str) -> None:
    """Load a stage-1 (RSNA classification) checkpoint into the rdnet_tiny backbone.

    Stage 1 trains the bare timm rdnet_tiny; SegRDNet keeps it at ``model.model``.
    Shape-mismatched entries (e.g. a stage-1 head of a different class count)
    are dropped with a warning instead of failing the run.
    """
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if isinstance(state, dict):
        for key in ('state_dict', 'model'):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise SystemExit(f'Unsupported stage-1 checkpoint structure: {checkpoint}')
    state = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state.items()}
    target = model.model
    model_state = target.state_dict()
    filtered = {}
    dropped = []
    for key, value in state.items():
        if key in model_state and model_state[key].shape == value.shape:
            filtered[key] = value
        else:
            dropped.append(key)
    missing, unexpected = target.load_state_dict(filtered, strict=False)
    coverage = len(filtered) / max(1, len(model_state))
    print(f'Stage-1 encoder checkpoint {checkpoint}: loaded {len(filtered)}/{len(model_state)} '
          f'backbone tensors ({coverage:.1%} coverage)')
    if dropped:
        print(f'  dropped (missing or shape-mismatched): {len(dropped)}, e.g. {dropped[:5]}')
    if unexpected:
        print(f'  unexpected keys ignored: {len(unexpected)}, e.g. {list(unexpected)[:5]}')
    if missing:
        print(f'  backbone tensors left at init: {len(missing)}, e.g. {list(missing)[:5]}')
    if coverage < 0.9:
        raise SystemExit(
            f'Stage-1 checkpoint covers only {coverage:.1%} of the backbone; refusing to '
            f'train from a mostly-uninitialized encoder. Check that the checkpoint is a '
            f'timm rdnet_tiny stage-1 run (train_stage_1.py).'
        )


def main():
    args = parse_args()
    cfg = Config(args)

    print("=" * 60)
    print("CHEN'S UNET (SegRDNet) RSNA ICH TRAINING CONFIG")
    print("=" * 60)
    print(f"Device: {cfg.device}")
    print(f"Processes: {cfg.world_size} (rank {cfg.rank}); GPUs available: {cfg.num_gpus}")
    if cfg.world_size > 1:
        print("  DistributedDataParallel: one process per GPU (forward hooks are per-process, hook-safe)")
    elif cfg.num_gpus > 1:
        print("  Only one GPU in use; launch via torch.distributed.run to use all GPUs")
    print(f"Epochs: {cfg.epochs}")
    if cfg.tiny_overfit:
        print("  ^ banner value only; tiny-overfit mode SKIPS epoch training: "
              "64 images, fixed optimizer steps, then exits")
    if cfg.smoke or cfg.tiny_overfit:
        modes = []
        if cfg.smoke:
            modes.append('smoke (train capped at 200 imgs, epochs capped at 2)')
        if cfg.tiny_overfit:
            modes.append(f'tiny-overfit (64 imgs, {cfg.tiny_overfit_steps} steps)')
        print(f"Mode: {', '.join(modes)}")
    print(f"Seed: {args.seed}")
    print(f"Batch Size: {cfg.batch_size}/GPU (effective: {cfg.batch_size * cfg.grad_accum_steps * cfg.world_size} with grad_accum={cfg.grad_accum_steps}, world={cfg.world_size})")
    print(f"Workers: {cfg.num_workers} (persistent: {cfg.persistent_workers})")
    consistency_txt = 'ON (paper Eq. 7)' if cfg.consistency == 'on' \
        else 'OFF (mse= still reported, monitor-only)'
    print(f"Loss: BCEWithLogitsLoss (pos_weight: {'on, cap ' + str(cfg.pos_weight_cap) if cfg.pos_weight else 'off'})"
          f" | ce weight {cfg.ce_weight}, deep supervision alpha {cfg.ds_weights}"
          f" | consistency MSE: {consistency_txt}, beta {cfg.mse_weights}")
    if cfg.encoder_checkpoint:
        print(f"Stage-1 encoder checkpoint: {cfg.encoder_checkpoint}")
    print(f"Labels ({cfg.num_classes}): {cfg.label_columns}")
    print(f"Pooling: {cfg.pooling}")
    print(f"Data: {os.path.join(cfg.data_dir, cfg.metadata_file)} | images: {os.path.join(cfg.data_dir, cfg.img_dir)}")
    print(f"Missing images: {'FAIL the run' if not cfg.filter_missing else 'dropped with a warning'}")
    print(f"Split: precomputed '{cfg.split_column}' column when present "
          f"(fallback: patient-level on '{cfg.patient_column}', val fraction {cfg.val_fraction}, seed {args.seed})")
    print(f"Rolling checkpoint.pt: {'saved' if cfg.save_checkpoints else 'DISABLED (--no-checkpoint; wandb + best_model.pth only)'}")
    print(f"Output: {cfg.save_path}")
    print(f"wandb: {'on, project ' + args.wandb_project + (f' (entity {args.wandb_entity})' if args.wandb_entity else '') if args.wandb else 'off'}")
    print(f"Resume: {args.resume or 'no (fresh run)'}")
    print("=" * 60)

    # Rank-offset seed for augmentation diversity; the split below uses an
    # explicit generator so it is identical on every rank
    set_random_seed(args.seed + cfg.rank)

    save_path = load_save_paths(cfg)
    if cfg.world_size > 1:
        holder = [save_path]
        dist.broadcast_object_list(holder, src=0)
        save_path = holder[0]
        print(f'Save path (broadcast from rank 0): {save_path}')
    else:
        print(f'Save path: {save_path}')
    os.makedirs(save_path, exist_ok=True)

    logger = SummaryWriter(save_path)

    # AMP setup
    use_amp = cfg.amp and hasattr(torch.cuda.amp, 'autocast')
    amp_dtype = torch.float16 if cfg.amp_dtype == 'float16' else torch.bfloat16
    amp_autocast = partial(torch.autocast, device_type=cfg.device.type, dtype=amp_dtype) if use_amp else suppress
    loss_scaler = torch.amp.GradScaler() if use_amp else None
    print(f"AMP: {'Enabled' if use_amp else 'Disabled'}")

    # Data
    train_transform = get_transforms(cfg.img_size, 'train')
    val_transform = get_transforms(cfg.img_size, 'val')

    train_df, val_df = load_and_split_data(args, cfg)
    img_dir = os.path.join(cfg.data_dir, cfg.img_dir)

    dataset_kwargs = dict(
        label_columns=cfg.label_columns,
        img_id_column=cfg.img_id_column,
        img_name_column=cfg.img_name_column,
        img_ext=cfg.img_ext,
    )
    train_dataset = ICHDataset(train_df, img_dir, transform=train_transform, **dataset_kwargs)
    val_dataset = ICHDataset(val_df, os.path.join(cfg.data_dir, cfg.val_img_dir),
                             transform=val_transform, **dataset_kwargs)
    print(f'Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}')

    # Shard the split across ranks when running DDP
    train_sampler = DistributedSampler(train_dataset, num_replicas=cfg.world_size, rank=cfg.rank,
                                       shuffle=True, seed=args.seed) if cfg.world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=cfg.world_size, rank=cfg.rank,
                                     shuffle=False) if cfg.world_size > 1 else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg.persistent_workers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.val_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.persistent_workers
    )

    # Model - evidence-map pooling selectable via --pooling
    model = SegRDNet(
        num_classes=cfg.num_classes,
        pooling=cfg.pooling,
    )
    if cfg.encoder_checkpoint:
        load_stage1_encoder(model, cfg.encoder_checkpoint)

    model.to(cfg.device)

    # SegRDNet reads intermediate features from self.activation, populated by
    # forward-hook closures bound to `self`. DataParallel would race on those
    # writes; DDP gives each GPU its own process and replica.
    if cfg.world_size > 1:
        model = NativeDDP(model, device_ids=[cfg.device.index] if cfg.device.type == 'cuda' else None,
                          find_unused_parameters=True)
        if cfg.is_main:
            print(f"Wrapped model in DistributedDataParallel (world_size={cfg.world_size})")

    if cfg.is_main:
        base = _unwrap_model(model)
        total_params = sum(p.numel() for p in base.parameters())
        trainable_params = sum(p.numel() for p in base.parameters() if p.requires_grad)
        print(f'Model: SegRDNet, Parameters: {total_params:,} | trainable: {trainable_params:,}')
        print(pretrained_weights_status(base, cfg.num_classes))

    # Loss: BCE with per-class pos_weight computed from the train split
    if cfg.pos_weight:
        pos = train_df[cfg.label_columns].sum().clip(lower=1.0)
        neg = len(train_df) - pos
        raw = (neg / pos).clip(upper=cfg.pos_weight_cap)
        pos_weight = torch.tensor(raw.values, dtype=torch.float32).to(cfg.device)
        print('BCE pos_weight (neg/pos per class, clamped at '
              f'{cfg.pos_weight_cap}): {dict(zip(cfg.label_columns, [round(float(v), 2) for v in raw]))}')
    else:
        pos_weight = None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight).to(cfg.device)

    # Optimizer
    if cfg.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(f'Unknown optimizer: {cfg.optimizer}')

    # Scheduler
    if cfg.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01)
    elif cfg.scheduler == 'step':
        step_size = args.sched_step_size or cfg.epochs // 3
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=args.sched_gamma)
    elif cfg.scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
    else:
        scheduler = None

    # Training
    print('\nStarting training...')

    # Tiny-overfit sanity mode: overfit 64 images, report label accuracy, exit
    if cfg.tiny_overfit:
        tiny_overfit(cfg, model, optimizer, loss_fn, amp_autocast, loss_scaler)
        logger.close()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        print('\nDone (tiny-overfit mode; skipping epoch training and checkpointing).')
        return 0

    # Resume: restore weights, optimizer, scheduler, best tracking and RNG states
    resume_state = None
    start_epoch = 0
    if args.resume:
        resume_path = args.resume
        if os.path.isdir(resume_path):
            resume_path = os.path.join(resume_path, 'checkpoint.pt')
        if not os.path.isfile(resume_path):
            raise SystemExit(f'Resume checkpoint not found: {resume_path}')
        resume_state = load_checkpoint(resume_path, model, optimizer, scheduler, cfg.device)
        start_epoch = resume_state['epoch'] + 1
        best_metric = resume_state.get('best_metric', float('-inf'))
        best_epoch = resume_state.get('best_epoch', 0)
        if resume_state.get('config') and resume_state['config'].get('consistency') != cfg.consistency:
            print(f"WARNING: checkpoint was trained with consistency="
                  f"{resume_state['config'].get('consistency')}, current value is {cfg.consistency}")
        print(f'Resumed from {resume_path}: continuing at epoch {start_epoch} '
              f'(best AUROC so far {best_metric:.4f} at epoch {best_epoch}). '
              f'Use the same --seed to reproduce the split.')
    else:
        # -inf so the first epoch always snapshots best_model.pth, even when
        # early AUROC is 0.5 (untrained multi-label models sit at chance)
        best_metric = float('-inf')
        best_epoch = 0

    run = init_wandb(args, resume_state=resume_state) if cfg.is_main else None
    wandb_run_id = run.id if run is not None else None

    for epoch in range(start_epoch, cfg.epochs):
        epoch_start = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_metrics = train_one_epoch(epoch, model, train_loader, optimizer, loss_fn,
                                        cfg, cfg.device, scheduler, amp_autocast, loss_scaler)
        val_metrics = validate(model, val_loader, loss_fn, cfg, cfg.device, amp_autocast)

        # Logging
        logger.add_scalar('Loss/train', train_metrics['loss'], epoch)
        logger.add_scalar('Loss/val', val_metrics['loss'], epoch)
        logger.add_scalar('AUC/train', train_metrics['auc_macro'], epoch)
        logger.add_scalar('AUC/val', val_metrics['auc_macro'], epoch)
        logger.add_scalar('F1/val', val_metrics['f1_macro'], epoch)

        # Save best model (by macro AUROC); metrics are global, so all ranks agree
        metric = val_metrics['auc_macro']
        if metric > best_metric:
            best_metric = metric
            best_epoch = epoch
            if cfg.is_main:
                torch.save(_unwrap_model(model).state_dict(), os.path.join(save_path, 'best_model.pth'))
                print(f'  -> Best model saved (AUROC: {best_metric:.4f})')

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(metric)

        # Rolling resume checkpoint + wandb metrics for this epoch (rank 0 only)
        lr_now = optimizer.param_groups[0]['lr']
        secs = time.time() - epoch_start
        if cfg.is_main:
            if cfg.save_checkpoints:
                save_checkpoint(
                    os.path.join(save_path, 'checkpoint.pt'), args, model, optimizer, scheduler,
                    epoch, best_metric, best_epoch, wandb_run_id=wandb_run_id,
                )
            wandb_log_epoch(
                run, epoch, lr_now, secs, train_metrics['loss'], val_metrics['loss'],
                train_metrics, val_metrics, cfg.label_columns,
            )

    if run is not None:
        run.finish()

    # All ranks are done training: sync once, then tear down the process group
    is_distributed = dist.is_available() and dist.is_initialized()
    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()

    if cfg.is_main:
        print(f'\n{"=" * 60}')
        print(f'Best validation AUROC (macro): {best_metric:.4f} at epoch {best_epoch}')
        print(f'{"=" * 60}')

        # Full (non-sharded) val loader so final metrics cover the whole split
        if is_distributed:
            val_loader = DataLoader(
                val_dataset,
                batch_size=cfg.val_batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
                pin_memory=True,
                persistent_workers=cfg.persistent_workers,
            )

        # Final evaluation with best model (fall back to current weights if
        # best_model.pth was never written)
        print('\n=== Final Evaluation (Best Model) ===')
        best_model_path = os.path.join(save_path, 'best_model.pth')
        if os.path.isfile(best_model_path):
            best_state = torch.load(best_model_path, map_location=cfg.device)
            _unwrap_model(model).load_state_dict(best_state)
        else:
            print('WARNING: best_model.pth was never saved (validation AUROC never '
                  'exceeded the initial best); evaluating the current weights instead.')
        final_metrics = validate(model, val_loader, loss_fn, cfg, cfg.device, amp_autocast)
        print(f"FINAL: AUC(macro)={final_metrics['auc_macro']:.4f}, F1(macro)={final_metrics['f1_macro']:.4f}, "
              f"LabelAcc={final_metrics['accuracy']:.4f}")

        logger.close()
        if is_distributed:
            print('\nDone! (Distributed: rank 0 wrote all outputs; other ranks exited earlier.)')
        else:
            print('\nDone!')


if __name__ == '__main__':
    main()

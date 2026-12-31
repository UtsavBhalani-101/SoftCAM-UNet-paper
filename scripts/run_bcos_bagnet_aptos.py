#!/usr/bin/env python3
"""Train the B-cos BagNet-33 model on APTOS, then score DDR lesion localization.

Training follows the B-cos v2 recipe (third_party/B-cos-v2/TRAINING.md and
bcos/experiments/ImageNet/bcos_final/experiment_parameters.py), NOT the
SoftCAM/ResNet baseline recipe:

- Adam, lr 1e-3, no weight decay.
- Cosine annealing over the epoch budget with 5 linear warmup epochs
  (warmup_decay 0.01).
- UniformOffLabelsBCEWithLogitsLoss: a class index t maps to the target
  vector [1/N, ..., 1 at t, ..., 1/N].
- AGC (adaptive gradient clipping, clip_factor 0.01, eps 1e-3), from
  bcos/training/agc.py.
- 6-channel input: RGB concatenated with inverted RGB, NO mean/std
  normalization (B-cos models are trained on unnormalized inputs; the
  uncentered BatchNorms handle scale).

Data protocol matches scripts/run_aptos_baseline.py conventions:
seeded torch.randperm 80/20 split of train.csv, same geometric/photometric
augmentations (minus Normalize), quadratic-weighted QWK as the headline
metric, and a "Best validation QWK: ... at epoch ..." summary line.

DDR evaluation (scores evidence maps against DDR lesion masks) follows the
same protocol as scripts/run_softcam_aptos_ddr.py: the B-cos per-grade
pre-pooling classifier maps play the role of SoftCAM's spatial evidence
maps; positive grades are weighted by predicted class probabilities,
per-image max-normalized, thresholded, and compared to the union lesion
mask with image-level Dice.

Training automatically launches one DDP process per visible GPU. Explicit
torchrun is supported too. The training batch is global. Validation, W&B,
checkpoints and paired figures run on rank zero. Use the standalone DDR
heatmap script for matched predicted-grade scores across both methods.

Examples:
  Training (Kaggle/T4):
    python scripts/run_bcos_bagnet_aptos.py --aptos-root <aptos> --output <run_dir> --train-only
  DDR evaluation only (after training):
    python scripts/run_bcos_bagnet_aptos.py --checkpoint <run_dir>/best_model.pth \
        --ddr-root <ddr> --output <run_dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import warnings

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score

import subprocess
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from _run_artifacts import apply_yaml_defaults, prepare_run, write_metrics  # noqa: E402
from _bcos_maps import contributions, save_comparison
from src.models import bcos_bagnet33  # noqa: E402

# Suppress torchvision's per-call antialias UserWarning and similar noise.
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# AGC (vendored from third_party/B-cos-v2/bcos/training/agc.py)
# ---------------------------------------------------------------------------

def unitwise_norm(x: torch.Tensor, norm_type: float = 2.0) -> torch.Tensor:
    if x.squeeze().ndim <= 1:
        dim = None
        keepdim = False
    elif x.ndim in (2, 3):
        dim = 1
        keepdim = True
    elif x.ndim == 4:  # OIHW
        dim = (1, 2, 3)
        keepdim = True
    else:
        raise ValueError(f"Expected 1 <= x.ndim <= 4. Got {x.ndim=}")
    return x.norm(norm_type, dim=dim, keepdim=keepdim)


def adaptive_clip_grad_(parameters, clip_factor: float = 0.01, eps: float = 1e-3,
                        norm_type: float = 2.0) -> None:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    for p in parameters:
        if p.grad is None:
            continue
        p_data = p.detach()
        g_data = p.grad.detach()
        max_norm = (
            unitwise_norm(p_data, norm_type=norm_type).clamp_(min=eps).mul_(clip_factor)
        )
        grad_norm = unitwise_norm(g_data, norm_type=norm_type)
        clipped_grad = g_data * (max_norm / grad_norm.clamp(min=1e-6))
        p.grad.detach().copy_(clipped_grad)


# ---------------------------------------------------------------------------
# Loss: UniformOffLabelsBCEWithLogitsLoss (bcos/modules/losses.py semantics)
# ---------------------------------------------------------------------------

class UniformOffLabelsBCEWithLogitsLoss(nn.Module):
    """BCE with off-labels equal to 1/N. Class t maps to [1/N, ..., 1, ..., 1/N]."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.off_label = 1.0 / num_classes

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_onehot = F.one_hot(target, num_classes=self.num_classes).float()
        off = torch.full_like(target_onehot, self.off_label)
        target_onehot = torch.where(target_onehot > 0, target_onehot, off)
        return F.binary_cross_entropy_with_logits(logits, target_onehot)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class APTOSDataset6ch(Dataset):
    """APTOS images as 6 channels: RGB concatenated with inverted RGB.

    No mean/std normalization: B-cos models consume unnormalized inputs.
    """

    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["id_code"]
        label = int(row["diagnosis"]) if "diagnosis" in row else 0
        img_path = os.path.join(self.img_dir, f"{img_id}.png")
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        rgb = image[:3]
        inverted = 1.0 - rgb
        return {
            "image": torch.cat([rgb, inverted], dim=0),
            "target": torch.tensor(label, dtype=torch.long),
        }


def get_transforms(img_size: int = 512, mode: str = "train"):
    """Same augmentations as the SoftCAM APTOS baseline, minus Normalize."""
    if mode == "train":
        return T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(degrees=30),
            T.RandomAffine(degrees=(-30, 30), translate=(0.1, 0.1), scale=(0.8, 1.2), shear=(-10, 10)),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            T.Resize((img_size, img_size), antialias=False),
            T.ToTensor(),
        ])
    return T.Compose([
        T.Resize((img_size, img_size), antialias=False),
        T.ToTensor(),
    ])


# ---------------------------------------------------------------------------
# Metrics (same conventions as the SoftCAM APTOS trainer)
# ---------------------------------------------------------------------------

def compute_all_metrics(probs: np.ndarray, preds: np.ndarray, targets: np.ndarray,
                        num_classes: int = 5):
    qwk = cohen_kappa_score(targets, preds, weights="quadratic")
    kappa = cohen_kappa_score(targets, preds)
    acc = float((preds == targets).mean())
    binary_acc = float(((preds >= 2) == (targets >= 2)).mean())
    cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))

    # Multiclass grade-classification Dice (equivalent to per-class F1),
    # matching the SoftCAM trainer's definition.
    true_positive = np.diag(cm).astype(float)
    dice_denominator = 2 * true_positive + (cm.sum(axis=0) - true_positive) + (cm.sum(axis=1) - true_positive)
    dice_per_class = np.divide(
        2 * true_positive, dice_denominator,
        out=np.zeros_like(true_positive), where=dice_denominator > 0,
    )
    per_class = []
    total = cm.sum()
    for k in range(num_classes):
        tp = float(cm[k, k])
        fp = float(cm[:, k].sum() - cm[k, k])
        fn = float(cm[k, :].sum() - cm[k, k])
        tn = float(total - tp - fp - fn)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        try:
            auc_k = float(roc_auc_score((targets == k).astype(int), probs[:, k]))
        except ValueError:
            auc_k = float("nan")
        per_class.append({
            "grade": k, "precision": precision, "recall": recall,
            "specificity": specificity, "f1": f1, "auc": auc_k,
            "support": int(cm[k, :].sum()),
        })
    try:
        auc_macro = float(roc_auc_score(targets, probs, multi_class="ovr", labels=list(range(num_classes))))
    except ValueError:
        auc_macro = float("nan")
    return {
        "qwk": float(qwk),
        "kappa": float(kappa),
        "accuracy": acc,
        "binary_acc_ge2": binary_acc,
        "confusion_matrix": cm.tolist(),
        "dice_per_class": dice_per_class.tolist(),
        "dice_macro": float(dice_per_class.mean()),
        "auc_macro": auc_macro,
        "per_class": per_class,
        "recall_by_grade": [c["recall"] for c in per_class],
        "pred_count_by_grade": [int((preds == k).sum()) for k in range(num_classes)],
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    base = model.module if isinstance(model, DDP) else model
    # Activation-map stats: the pre-pooling fc output is the B-cos per-grade
    # evidence map; mean|A| and fraction positive mirror the SoftCAM trainer.
    map_stats = {"abs_sum": 0.0, "n": 0, "pos": 0}

    def capture_maps(_module, _inputs, output):
        detached = output.detach()
        map_stats["abs_sum"] += detached.abs().sum().item()
        map_stats["n"] += detached.numel()
        map_stats["pos"] += int((detached > 0).sum().item())

    hook = base.fc.register_forward_hook(capture_maps)
    all_probs, all_preds, all_targets, total_loss = [], [], [], 0.0
    try:
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            logits = model(images)
            total_loss += criterion(logits, targets).item() * images.size(0)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    finally:
        hook.remove()
    probs = np.concatenate(all_probs)
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    metrics = compute_all_metrics(probs, preds, targets)
    metrics["loss"] = total_loss / len(loader.dataset)
    n = max(1, map_stats["n"])
    metrics["map_stats"] = {
        "mean_abs": map_stats["abs_sum"] / n,
        "frac_pos": map_stats["pos"] / n,
    }
    return metrics


def print_epoch_summary(epoch, num_epochs, secs, lr, train_loss, val_loss,
                        train_metrics, val_metrics):
    print(f"ep {epoch}/{num_epochs} | lr {lr:.2e} | {secs:.0f}s", flush=True)
    print(f"loss | train total {train_loss:.4f} (BCE) | val BCE {val_loss:.4f}", flush=True)
    print(
        f"train: qwk {train_metrics['qwk']:.3f} acc {train_metrics['accuracy']:.3f} "
        f"dice {train_metrics['dice_macro']:.3f} auc {train_metrics['auc_macro']:.3f} | "
        f"val: qwk {val_metrics['qwk']:.3f} acc {val_metrics['accuracy']:.3f} "
        f"dice {val_metrics['dice_macro']:.3f} auc {val_metrics['auc_macro']:.3f} "
        f"kappa {val_metrics['kappa']:.3f}",
        flush=True,
    )
    print(f"val recall by grade: {[round(r, 3) for r in val_metrics['recall_by_grade']]}", flush=True)
    print(f"val predicted count by grade: {val_metrics['pred_count_by_grade']}", flush=True)
    print(f"val binary accuracy (grade >= 2): {val_metrics['binary_acc_ge2']:.3f}", flush=True)
    train_maps = train_metrics["map_stats"]
    val_maps = val_metrics["map_stats"]
    print(
        f"activation maps | train mean|A| {train_maps['mean_abs']:.4f}, "
        f"frac>0 {train_maps['frac_pos']:.4f} | val mean|A| {val_maps['mean_abs']:.4f}, "
        f"frac>0 {val_maps['frac_pos']:.4f}",
        flush=True,
    )
    for c in val_metrics["per_class"]:
        print(
            f"  grade {c['grade']}: precision {c['precision']:.3f} recall {c['recall']:.3f} "
            f"specificity {c['specificity']:.3f} F1/Dice {c['f1']:.3f} AUC {c['auc']:.3f} "
            f"support {c['support']}",
            flush=True,
        )
    print("val confusion matrix (rows = true grade, columns = predicted grade):", flush=True)
    for row in val_metrics["confusion_matrix"]:
        print("   " + "".join(f"{v:>6}" for v in row), flush=True)


# ---------------------------------------------------------------------------
# Scheduler: cosine annealing with linear warmup (B-cos LRSchedulerFactory)
# ---------------------------------------------------------------------------

def build_scheduler(optimizer, warmup_epochs: int, num_epochs: int, warmup_decay: float):
    def fn(epoch: int) -> float:
        if epoch < warmup_epochs:
            return warmup_decay + (1.0 - warmup_decay) * epoch / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_metric, best_epoch, cfg):
    model_to_save = model.module if isinstance(model, DDP) else model
    extra = cfg if isinstance(cfg, dict) else {}
    state = {
        "epoch": epoch,
        "model": model_to_save.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_metric": best_metric,
        "best_epoch": best_epoch,
        "config": cfg,
        # Top-level copies so a resume restores the best-loss trackers; the
        # resume path reads state["best_loss"], not state["config"]["best_loss"].
        "best_loss": float(extra.get("best_loss", float("inf"))),
        "best_loss_epoch": int(extra.get("best_loss_epoch", -1)),
    }
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(args, run_dir: Path | None):
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if args.batch_size < 1 or args.batch_size % world:
        raise ValueError("--batch-size is global and must be a positive multiple of WORLD_SIZE")
    set_seed(args.seed + rank)
    num_classes = 5

    train_csv = os.path.join(args.aptos_root, "train.csv")
    train_imgs = os.path.join(args.aptos_root, "train_images")

    full_dataset = APTOSDataset6ch(train_csv, train_imgs, transform=None)
    split_rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(full_dataset), generator=split_rng).tolist()
    train_size = int(0.8 * len(full_dataset))
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    if args.smoke and len(train_indices) > 200:
        train_indices = train_indices[:200]
        print("Smoke mode: training set capped at 200 images", flush=True)

    train_source = APTOSDataset6ch(train_csv, train_imgs, get_transforms(args.img_size, "train"))
    val_source = APTOSDataset6ch(train_csv, train_imgs, get_transforms(args.img_size, "val"))
    train_dataset = Subset(train_source, train_indices)
    val_dataset = Subset(val_source, val_indices)
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}", flush=True)

    sampler = DistributedSampler(train_dataset, seed=args.seed, drop_last=True) if world > 1 else None
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size // world, sampler=sampler, shuffle=sampler is None,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    # Train-eval subset: training images scored with val transforms, same
    # convention as the SoftCAM trainer's train-eval subset.
    train_eval_n = min(getattr(args, "train_eval_n", 800), len(train_indices))
    train_eval_dataset = Subset(val_source, train_indices[:train_eval_n])
    train_eval_loader = DataLoader(
        train_eval_dataset, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        persistent_workers=args.workers > 0,
    )

    model = bcos_bagnet33(num_classes=num_classes, in_chans=6)
    model.to(device)
    if not len(train_loader):
        raise ValueError("Training set smaller than one global batch")
    if world > 1:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    base = model.module if world > 1 else model

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model: B-cos BagNet-33, parameters: {param_count:,}", flush=True)

    criterion = UniformOffLabelsBCEWithLogitsLoss(num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = build_scheduler(optimizer, args.warmup_epochs, args.epochs, args.warmup_decay)

    best_qwk, best_qwk_epoch = -1.0, -1
    best_loss, best_loss_epoch = float("inf"), -1
    start_epoch = 0
    if args.resume and Path(args.resume).is_file():
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        (model.module if isinstance(model, DDP) else model).load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"]
        best_qwk, best_qwk_epoch = state["best_metric"], state["best_epoch"]
        best_loss = state.get("best_loss", float("inf"))
        best_loss_epoch = state.get("best_loss_epoch", -1)
        print(f"Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    wandb_run = None
    if rank == 0 and getattr(args, "wandb", False):
        try:
            import wandb
            wandb_run = wandb.init(
                project=args.wandb_project, entity=args.wandb_entity,
                name=run_dir.name, config=vars(args), resume="allow",
            )
            print(f"wandb: run {wandb_run.url}", flush=True)
        except Exception as exc:
            print(f"wandb disabled ({exc}); logging to console only", flush=True)
            wandb_run = None

    if rank == 0:
        ckpt_path = run_dir / "checkpoint.pth"
        best_path = run_dir / "best_model.pth"
    epoch_rows = []
    global_step = start_epoch * len(train_loader)
    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        t0 = datetime.now()
        running_loss, seen = 0.0, 0
        num_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            adaptive_clip_grad_(model.parameters(), clip_factor=0.01, eps=1e-3)
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            seen += images.size(0)
            if batch_idx % 20 == 0 or batch_idx == num_batches - 1:
                batch_loss = loss.detach().clone()
                if world > 1:
                    dist.all_reduce(batch_loss)
                    batch_loss /= world
                if rank == 0:
                    print(f"ep {epoch} [{batch_idx}/{num_batches}] BCE {batch_loss.item():.3f}", flush=True)
                if wandb_run is not None:
                    wandb_run.log({"batch/bce": batch_loss.item(), "epoch": epoch}, step=global_step)
            global_step += 1
        scheduler.step()
        # Rank zero scores the entire unsampled split once, without DDP collectives.
        if world > 1:
            totals = torch.tensor([running_loss, seen], device=device, dtype=torch.float64)
            dist.all_reduce(totals)
            running_loss, seen = totals.tolist()
            if rank != 0:
                dist.barrier()
                continue
        train_loss = running_loss / seen

        val_metrics = evaluate(base, val_loader, criterion, device)
        train_eval_metrics = evaluate(base, train_eval_loader, criterion, device)
        secs = (datetime.now() - t0).total_seconds()
        lr_now = optimizer.param_groups[0]["lr"]
        print_epoch_summary(epoch + 1, args.epochs, secs, lr_now,
                            train_loss, val_metrics["loss"],
                            train_eval_metrics, val_metrics)
        epoch_rows.append({
            "epoch": epoch + 1, "seconds": secs, "lr": lr_now,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"], "val_qwk": val_metrics["qwk"],
            "val_accuracy": val_metrics["accuracy"],
            "train_eval_qwk": train_eval_metrics["qwk"],
            "train_eval_auc": train_eval_metrics["auc_macro"],
        })
        if val_metrics["loss"] < best_loss:
            best_loss, best_loss_epoch = val_metrics["loss"], epoch + 1
            print(f"Epoch: {epoch + 1}, loss {val_metrics['loss']:.6f}", flush=True)
            save_checkpoint(best_path, model, optimizer, scheduler, epoch + 1,
                            best_qwk, best_qwk_epoch,
                            {"img_size": args.img_size, "seed": args.seed,
                             "num_classes": num_classes,
                             "best_loss": best_loss, "best_loss_epoch": best_loss_epoch})
        if val_metrics["qwk"] > best_qwk:
            best_qwk, best_qwk_epoch = val_metrics["qwk"], epoch + 1
        save_checkpoint(ckpt_path, model, optimizer, scheduler, epoch + 1,
                        best_qwk, best_qwk_epoch,
                        {"img_size": args.img_size, "seed": args.seed,
                         "num_classes": num_classes,
                         "best_loss": best_loss, "best_loss_epoch": best_loss_epoch})
        if wandb_run is not None:
            payload = {
                "epoch": epoch + 1, "lr": lr_now, "epoch_time_s": secs,
                "loss/train": train_loss, "loss/val": val_metrics["loss"],
                "train_eval/qwk": train_eval_metrics["qwk"],
                "train_eval/acc": train_eval_metrics["accuracy"],
                "train_eval/dice": train_eval_metrics["dice_macro"],
                "train_eval/auc": train_eval_metrics["auc_macro"],
                "val/qwk": val_metrics["qwk"], "val/acc": val_metrics["accuracy"],
                "val/dice": val_metrics["dice_macro"], "val/auc": val_metrics["auc_macro"],
                "val/kappa": val_metrics["kappa"],
                "val/binary_acc_ge2": val_metrics["binary_acc_ge2"],
            }
            for grade, recall in enumerate(val_metrics["recall_by_grade"]):
                payload[f"val/recall_grade_{grade}"] = recall
                payload[f"val/pred_count_grade_{grade}"] = val_metrics["pred_count_by_grade"][grade]
            cm_table = wandb.Table(columns=["gt\\pred"] + [str(i) for i in range(5)])
            for grade, row in enumerate(val_metrics["confusion_matrix"]):
                cm_table.add_data(str(grade), *row)
            payload["val/confusion_matrix"] = cm_table
            wandb_run.log(payload, step=global_step)
            global_step += 1
        if world > 1:
            dist.barrier()

    if rank != 0:
        return None

    if wandb_run is not None:
        wandb_run.finish()

    print(f"Best validation QWK: {best_qwk:.4f} at epoch {best_qwk_epoch}", flush=True)
    print(f"Best validation loss: {best_loss:.6f} at epoch {best_loss_epoch}", flush=True)

    # Final evaluation with the best model, same output format as the
    # SoftCAM trainer so _run_artifacts.write_metrics can scrape it.
    state = torch.load(best_path, map_location="cpu", weights_only=False)
    (model.module if isinstance(model, DDP) else model).load_state_dict(state["model"])
    print("\n=== Final Evaluation (Best Model) ===", flush=True)
    final_metrics = evaluate(base, val_loader, criterion, device)
    print(
        f"FINAL: QWK={final_metrics['qwk']:.4f}, Acc={final_metrics['accuracy']:.4f}, "
        f"Dice={final_metrics['dice_macro']:.4f}, AUC={final_metrics['auc_macro']:.4f}",
        flush=True,
    )
    print(f"Per-grade classification Dice: {['%.4f' % d for d in final_metrics['dice_per_class']]}", flush=True)
    print(f"Confusion Matrix:\n{np.array(final_metrics['confusion_matrix'])}", flush=True)

    try:
        generate_aptos_heatmaps(args, best_path, run_dir)
    except Exception as exc:
        print(f"APTOS heatmap generation failed (non-fatal): {exc}", flush=True)

    # Merge with any prior history (resume) instead of truncating it; skip
    # entirely when no epoch ran in this session (resume at the last epoch).
    history_path = run_dir / "epoch_history.csv"
    prior_rows: list[dict] = []
    if history_path.is_file():
        with history_path.open(newline="", encoding="utf-8") as handle:
            prior_rows = [dict(row) for row in csv.DictReader(handle)]
    merged: dict[int, dict] = {}
    for row in prior_rows + epoch_rows:
        try:
            merged[int(row["epoch"])] = row
        except (KeyError, TypeError, ValueError):
            continue
    if merged:
        ordered = [merged[key] for key in sorted(merged)]
        with history_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ordered[0]))
            writer.writeheader()
            writer.writerows(ordered)
    return best_qwk, best_qwk_epoch, best_loss, best_loss_epoch


# ---------------------------------------------------------------------------
# DDR lesion evaluation (protocol from scripts/run_softcam_aptos_ddr.py)
# ---------------------------------------------------------------------------

def load_union_mask(mask_paths, shape):
    union = np.zeros(shape, dtype=np.uint8)
    for path in mask_paths:
        with Image.open(path) as mask:
            array = np.array(mask.convert("L"))
        if array.shape != shape:
            continue
        union = np.maximum(union, (array > 0).astype(np.uint8))
    return union


@torch.no_grad()
def grade_evidence_maps(model, images: torch.Tensor) -> torch.Tensor:
    """Per-grade spatial evidence maps: the pre-pooling B-cos classifier map.

    In B-cos explanation mode the network is dynamically linear, so the
    fc's per-position output IS the per-grade contribution map; its global
    average is the logit (up to the constant logit bias).
    """
    with model.explanation_mode():
        maps = model.fc(model.forward_features(images))
    return maps


# ---------------------------------------------------------------------------
# Visualizations (APTOS per-grade heatmaps and DDR lesion overlays)
# ---------------------------------------------------------------------------

def generate_aptos_heatmaps(args, checkpoint_path: Path, run_dir: Path):
    """Per-grade evidence heatmaps for a few held-out APTOS images."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = bcos_bagnet33(num_classes=5, in_chans=6)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    img_size = state.get("config", {}).get("img_size", args.img_size)
    model.to(device).eval()

    df = pd.read_csv(os.path.join(args.aptos_root, "train.csv"))
    split_rng = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(df), generator=split_rng).tolist()
    val_indices = indices[int(0.8 * len(df)):]
    transform = get_transforms(img_size=img_size, mode="val")

    # Up to 2 images per grade, deterministic.
    chosen = []
    rng = np.random.RandomState(args.seed)
    for grade in range(5):
        grade_rows = [i for i in val_indices if int(df.iloc[i]["diagnosis"]) == grade]
        rng.shuffle(grade_rows)
        chosen.extend(grade_rows[:2])

    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for row_idx in chosen:
        row = df.iloc[row_idx]
        img_id = str(row["id_code"])
        path = os.path.join(args.aptos_root, "train_images", f"{img_id}.png")
        with Image.open(path) as source:
            image = source.convert("RGB")
            background = image.resize((img_size, img_size))
            rgb = transform(image).unsqueeze(0).to(device)
        tensor = torch.cat([rgb, 1.0 - rgb], dim=1)
        maps = grade_evidence_maps(model, tensor)[0]  # [5, h, w]
        grade = int(maps.mean((-1, -2)).argmax())
        save_comparison(figures_dir / f"aptos_{img_id}_comparison.png", image, grade,
                        *contributions(model, tensor, grade), model.logit_bias)
        maps = F.interpolate(maps[None], size=(img_size, img_size), mode="bilinear",
                             align_corners=False)[0].float().cpu().numpy()

        fig, axes = plt.subplots(1, 6, figsize=(22, 4))
        axes[0].imshow(background)
        axes[0].set_title(f"img {img_id}\ntrue grade {int(row['diagnosis'])}")
        axes[0].axis("off")
        for grade in range(5):
            grade_map = maps[grade]
            if grade_map.max() > 0:
                grade_map = grade_map / grade_map.max()
            axes[grade + 1].imshow(background)
            axes[grade + 1].imshow(grade_map, cmap="jet", alpha=0.5)
            axes[grade + 1].set_title(f"grade {grade} evidence")
            axes[grade + 1].axis("off")
        fig.tight_layout()
        fig.savefig(figures_dir / f"aptos_heatmap_{img_id}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    print(f"APTOS heatmaps: {len(chosen)} images -> {figures_dir}", flush=True)


def save_ddr_overlay(run_dir: Path, image: Image.Image, scores: np.ndarray,
                     prediction: np.ndarray, target: np.ndarray, image_id: str,
                     original_size: tuple):
    """One panel figure: image, evidence map, thresholded prediction, mask."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    background = image.resize((original_size[1], original_size[0]))
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(background)
    axes[0].set_title(f"DDR {image_id}")
    axes[1].imshow(scores, cmap="jet")
    axes[1].set_title("evidence map (max-norm)")
    axes[2].imshow(background)
    axes[2].imshow(prediction, cmap="Reds", alpha=0.5)
    axes[2].set_title("thresholded prediction")
    axes[3].imshow(background)
    axes[3].imshow(target, cmap="Greens", alpha=0.5)
    axes[3].set_title("union lesion mask")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(figures_dir / f"ddr_overlay_{image_id}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def evaluate_ddr(args, checkpoint_path: Path, run_dir: Path) -> dict[str, Any]:
    from check_ddr_kaggle import collect_masks, discover, find_image_for

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = bcos_bagnet33(num_classes=5, in_chans=6)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    img_size = state.get("config", {}).get("img_size", args.img_size)
    model.to(device).eval()

    discovered = discover(str(args.ddr_root.resolve()))
    masks_by_type = collect_masks(discovered["mask_dirs"])
    image_ids: set[str] = set()
    for per_image in masks_by_type.values():
        image_ids.update(per_image)
    if not image_ids:
        raise RuntimeError("No DDR lesion masks found; check --ddr-root.")

    transform = get_transforms(img_size=img_size, mode="val")
    per_image_rows = []
    skipped_no_positive = empty_target_false_positives = empty_target_images = 0
    total_intersection = total_predicted = total_ground_truth = 0
    missing_images = []
    overlays_saved = 0

    for index, image_id in enumerate(sorted(image_ids), start=1):
        image_path = find_image_for(image_id, discovered["image_dirs"])
        if image_path is None:
            missing_images.append(image_id)
            continue
        mask_paths = [path for by_image in masks_by_type.values()
                      for path in by_image.get(image_id, [])]
        if not mask_paths:
            continue
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            original_size = (image.height, image.width)
            rgb = transform(image).unsqueeze(0).to(device)
        tensor = torch.cat([rgb, 1.0 - rgb], dim=1)  # 6 channels, unnormalized
        target = load_union_mask(mask_paths, original_size)

        with torch.no_grad():
            logits = model(tensor)
            evidence = grade_evidence_maps(model, tensor)
            grade_weights = torch.softmax(logits, dim=1)[:, 1:]
            any_dr_map = (F.relu(evidence[:, 1:]) * grade_weights[:, :, None, None]).sum(dim=1, keepdim=True)
            resized = F.interpolate(any_dr_map, size=original_size, mode="bilinear", align_corners=False)
        scores = resized[0, 0].float().cpu().numpy()
        max_score = float(scores.max()) if scores.size else 0.0
        if max_score > 0:
            scores = scores / max_score
        prediction = scores >= args.lesion_threshold
        if overlays_saved < 4:
            save_ddr_overlay(run_dir, image, scores, prediction,
                             target.astype(float), image_id, original_size)
            grade = int(logits[0].argmax())
            save_comparison(run_dir / f"ddr_{image_id}_comparison.png", image, grade,
                            *contributions(model, tensor, grade), model.logit_bias)
            overlays_saved += 1
        positive_pixels = int(target.sum())
        predicted_pixels = int(prediction.sum())
        intersection = int(np.logical_and(prediction, target).sum())
        total_intersection += intersection
        total_predicted += predicted_pixels
        total_ground_truth += positive_pixels
        dice = None
        if positive_pixels:
            dice = float(2 * intersection / (predicted_pixels + positive_pixels))
        else:
            empty_target_images += 1
            if predicted_pixels:
                empty_target_false_positives += 1
        per_image_rows.append({
            "image_id": image_id,
            "image_path": image_path,
            "mask_count": len(mask_paths),
            "predicted_grade": int(logits.argmax(dim=1).item()),
            "positive_lesion_pixels": positive_pixels,
            "predicted_lesion_pixels": predicted_pixels,
            "image_pixels": int(target.size),
            "any_lesion_dice": dice,
        })
        if index % 25 == 0 or index == len(image_ids):
            print(f"DDR lesion inference: {index}/{len(image_ids)} annotated image IDs", flush=True)

    evaluated = [row["any_lesion_dice"] for row in per_image_rows if row["any_lesion_dice"] is not None]
    if not evaluated:
        raise RuntimeError("No matched DDR images had positive lesion pixels.")
    micro_dice = (
        float(2 * total_intersection / (total_predicted + total_ground_truth))
        if total_predicted + total_ground_truth else 1.0
    )
    result = {
        "metric": "macro_image_dice_any_lesion",
        "score": float(np.mean(evaluated)),
        "global_micro_dice": micro_dice,
        "definition": (
            "Per-image Dice comparing the thresholded, per-image-max-normalized, upsampled, "
            "probability-weighted positive-grade B-cos contribution map (pre-pooling fc map, "
            "explanation mode) with the union of all available DDR lesion masks. The reported "
            "score is the unweighted mean over images with at least one positive mask pixel."
        ),
        "interpretation": (
            "Any-lesion evidence localization only. The model channels encode DR grades, not "
            "lesion types; this is not DR grading accuracy or lesion-type classification."
        ),
        "checkpoint": str(checkpoint_path.resolve()),
        "ddr_root": str(args.ddr_root.resolve()),
        "network": "bcos_bagnet33",
        "input_size": img_size,
        "annotated_image_ids": len(image_ids),
        "matched_images": len(per_image_rows),
        "images_scored": len(evaluated),
        "images_without_positive_pixels_skipped": empty_target_images,
        "empty_target_images_with_false_positive_map": empty_target_false_positives,
        "lesion_threshold_after_per_image_max_normalization": args.lesion_threshold,
        "missing_images": missing_images,
        "device": str(device),
        "threshold_tuning": "none; fixed threshold applied identically to all models",
    }
    with (run_dir / "ddr_lesion_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    with (run_dir / "ddr_lesion_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_image_rows[0]))
        writer.writeheader()
        writer.writerows(per_image_rows)
    print(f"DDR any-lesion macro image Dice: {result['score']:.6f} "
          f"(micro {micro_dice:.6f}) over {len(evaluated)} images", flush=True)
    print("Checkpoint evaluated:", checkpoint_path, flush=True)
    print("DDR root:", args.ddr_root, flush=True)
    print("Results:", run_dir / "ddr_lesion_metrics.json", flush=True)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs" / "bcos_bagnet_aptos.yaml")
    parser.add_argument("--aptos-root", type=Path, default=os.environ.get("MICCAI_DATA_ROOT"),
                        help="APTOS root containing train.csv and train_images/ (training only)")
    parser.add_argument("--ddr-root", type=Path, default=None,
                        help="DDR root containing images and lesion mask folders")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output run directory (default: results/bcos_bagnet_aptos/<timestamp>)")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Existing checkpoint; skips APTOS training, runs DDR evaluation only")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Checkpoint to resume training from")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32, help="Global batch across all ranks")
    parser.add_argument("--val-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--warmup-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lesion-threshold", type=float, default=0.5,
                        help="Threshold after per-image max normalization of evidence maps")
    parser.add_argument("--train-eval-n", type=int, default=800,
                        help="Training images re-scored with val transforms each epoch")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True,
                        help="Log epochs to wandb (disabled automatically if login fails)")
    parser.add_argument("--wandb-project", default="bcos-bagnet-aptos")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--train-only", action="store_true", help="Skip DDR evaluation")
    parser.add_argument("--smoke", action="store_true", help="Cap the training set at 200 images")
    apply_yaml_defaults(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if args.checkpoint is None and "RANK" not in os.environ and torch.cuda.device_count() > 1:
        return subprocess.call([sys.executable, "-m", "torch.distributed.run", "--standalone",
                                f"--nproc-per-node={torch.cuda.device_count()}", *sys.argv])
    if args.checkpoint is not None and int(os.environ.get("RANK", "0")):
        return 0
    if world > 1 and args.checkpoint is None:
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo")
    try:
        return run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run(args):
    root = ROOT
    output_root = (args.output or root / "results" / "bcos_bagnet_aptos").resolve()

    training = args.checkpoint is None
    if training and not args.aptos_root:
        raise SystemExit("Pass --aptos-root (or set MICCAI_DATA_ROOT) for training.")
    if not training and not args.ddr_root and not args.train_only:
        raise SystemExit("Pass --ddr-root for DDR evaluation (or --train-only).")

    if dist.is_initialized() and dist.get_rank() != 0:
        train(args, None)
        return 0

    if args.output:
        run_dir = args.output.resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run_dir = output_root / run_id
    prepare_run(run_dir, {
        "model": "B-cos BagNet-33", "comparison_task": "aptos_validation",
        "dataset": "APTOS 2019", "aptos_root": str(args.aptos_root),
        "epochs": args.epochs, "batch_size": args.batch_size,
        "world_size": dist.get_world_size() if dist.is_initialized() else 1,
        "lr": args.lr, "warmup_epochs": args.warmup_epochs,
        "loss": "UniformOffLabelsBCEWithLogitsLoss (off label 1/N)",
        "optimizer": "Adam + AGC (clip_factor 0.01)",
        "input": "6-channel RGB + inverted RGB, unnormalized",
        "img_size": args.img_size, "seed": args.seed, "smoke": args.smoke,
    })
    print(f"Run directory: {run_dir}", flush=True)

    if training:
        best_qwk, best_qwk_epoch, best_loss, best_loss_epoch = train(args, run_dir)
        write_metrics(run_dir, "B-cos BagNet-33", 0,
                      f"Best validation QWK: {best_qwk} at epoch {best_qwk_epoch}")
        # Standalone eval convention (same as the sparse-activation runs):
        # metrics.json with status completed + the run config alongside it.
        metrics_path = run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["status"] = "completed"
        metrics["best_loss"] = best_loss
        metrics["best_loss_epoch"] = best_loss_epoch
        metrics["checkpoint"] = str((run_dir / "best_model.pth").resolve())
        metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with (run_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump({k: str(v) for k, v in vars(args).items()}, handle, sort_keys=True)

    if not args.train_only:
        checkpoint_path = args.checkpoint or (run_dir / "best_model.pth")
        if not Path(checkpoint_path).is_file():
            raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
        if not args.ddr_root:
            raise SystemExit("Pass --ddr-root for DDR evaluation.")
        result = evaluate_ddr(args, Path(checkpoint_path), run_dir)
        metrics_path = run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {
            "schema_version": 1, "model": "B-cos BagNet-33", "status": "evaluation_only", "validation": {}
        }
        metrics["ddr_lesion_localization"] = result
        metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the SegRDNet (UNet) RSNA ICH baseline and archive raw console output.

Mirror of run_unet_baseline.py for the multi-label ICH runs. Differences:
the trainer is train_scripts/train_ich.py (BCE, patient-level split, AUROC),
a --consistency {on,off} flag selects the paper's Eq. 7 consistency term,
and the summary reports best validation macro AUROC instead of QWK.

Multi-GPU: when more than one GPU is visible, the trainer is launched through
torch.distributed.run (DDP, one process per GPU). Pass --no-multi-gpu to keep
a single-GPU run. The trainer caps the per-step batch size and compensates
with gradient accumulation, so the target effective batch size is forwarded.

Run from the project root (or pass --project-root). Set
MICCAI_RSNA_ICH_DATA_ROOT or pass --data-dir.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required to determine the available GPU count.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("MICCAI_RSNA_ICH_DATA_ROOT"))
    parser.add_argument("--metadata-file", default="sample_95k.parquet",
                        help="Metadata table (parquet or csv) inside --data-dir")
    parser.add_argument("--img-dir", default="images")
    parser.add_argument("--val-img-dir", default=None,
                        help="Image folder for the validation split (default: same as --img-dir)")
    parser.add_argument("--label-columns", default="epidural,intraparenchymal,intraventricular,subarachnoid,subdural,any",
                        help="Comma-separated 0/1 label columns, in model output order")
    parser.add_argument("--img-id-column", default="image_id")
    parser.add_argument("--img-name-column", default=None)
    parser.add_argument("--patient-column", default="patient")
    parser.add_argument("--split-column", default="split",
                        help="Precomputed split column in the metadata (empty string to force a seeded re-split)")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--max-train-samples", default=None, type=int,
                        help="Cap training rows (all positives + sampled negatives)")
    parser.add_argument("--no-filter-missing", action="store_true",
                        help="Fail on missing image files instead of dropping those rows")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32, help="Target effective batch size (grad accumulation)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--pooling", default="lse", choices=["lse", "avg"], type=str,
                        help="Spatial pooling of the evidence maps forwarded to the trainer")
    parser.add_argument("--consistency", default=None, choices=["on", "off"], type=str,
                        help="Cross-scale MSE consistency term (paper Eq. 7); deep supervision is always on. "
                             "Unset with --paper-hparams: the paper default (on) applies")
    parser.add_argument("--paper-hparams", action="store_true",
                        help="Chen & Kuo Appendix C recipe: SGD + step scheduler, ce weight 2, "
                             "alpha 0.5/0.25/0.125, beta 0.5/0.25/0.125, consistency on")
    parser.add_argument("--optimizer", default=None, choices=["adamw", "sgd"],
                        help="Optimizer override (default: trainer's adamw; paper: sgd)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override")
    parser.add_argument("--scheduler", default=None, choices=["cosine", "step", "plateau"],
                        help="Scheduler override (paper: step)")
    parser.add_argument("--ce-weight", type=float, default=None)
    parser.add_argument("--ds-alpha", default=None, type=str,
                        help="Deep-supervision weights l3,l2,l1,l0 (paper: 0.5,0.25,0.125)")
    parser.add_argument("--mse-beta", default=None, type=str,
                        help="MSE consistency weights (paper: 0.5,0.25,0.125)")
    parser.add_argument("--encoder-checkpoint", default=None, type=Path,
                        help="Stage-1 RSNA checkpoint for the rdnet_tiny backbone")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-multi-gpu", action="store_true",
                        help="Force single-GPU training even when multiple GPUs are visible")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: train on 200 images, 2 epochs")
    parser.add_argument("--tiny-overfit", action="store_true",
                        help="Overfit 64 images for N steps and print label accuracy, then exit")
    parser.add_argument("--tiny-overfit-steps", type=int, default=50,
                        help="Optimizer steps for --tiny-overfit (use 200+ for this 58M-param model)")
    # wandb / resume pass-through
    parser.add_argument("--wandb", action="store_true", help="Forward wandb logging to the trainer")
    parser.add_argument("--wandb-project", default="MICCAI", type=str)
    parser.add_argument("--wandb-entity", default=None, type=str)
    parser.add_argument("--wandb-run-name", default=None, type=str)
    parser.add_argument("--resume", default=None, type=str,
                        help="Resume the trainer from checkpoint.pt: file path or its directory")
    return parser.parse_args()


def run_and_archive(label: str, command: list[str], cwd: Path, log_path: Path) -> tuple[int, str]:
    """Stream a child training run to the notebook and a raw Markdown log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# {label} baseline raw output",
        "",
        f"- Started: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Working directory: `{cwd}`",
        f"- Command: `{shlex.join(command)}`",
        "",
        "```text",
    ]
    captured: list[str] = []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HF_HUB_VERBOSITY", "error")

    with log_path.open("w", encoding="utf-8", newline="") as log_file:
        log_file.write("\n".join(header) + "\n")
        log_file.flush()
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            captured.append(line)
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
        return_code = process.wait()
        log_file.write("\n```\n")
        log_file.write(f"\nExit code: {return_code}\n")

    return return_code, "".join(captured)


def extract_best_metric(output: str) -> str:
    matches = re.findall(r"Best validation AUROC \(macro\):\s*([0-9.]+)\s+at epoch\s+(\d+)", output)
    return f"{matches[-1][0]} (epoch {matches[-1][1]})" if matches else "not found"


def find_unet_script(root: Path) -> Path:
    script = root / "third_party" / "chen_unet" / "train_scripts" / "train_ich.py"
    if not script.is_file():
        raise SystemExit("Could not locate UNet train_scripts/train_ich.py under the project root.")
    return script


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    if not args.data_dir:
        raise SystemExit("Set MICCAI_RSNA_ICH_DATA_ROOT or pass --data-dir to the RSNA ICH data directory.")
    data_dir = Path(args.data_dir).resolve()
    output_root = (args.output or root / "results").resolve()
    unet_script = find_unet_script(root)
    unet_dir = unet_script.parent.parent

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_ddp = gpu_count > 1 and not args.no_multi_gpu
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    archive_dir = output_root / "segrdnet_ich_baseline_raw_logs" / run_id

    interpreter = sys.executable or "python"
    command = []
    if use_ddp:
        command.extend([interpreter, "-m", "torch.distributed.run",
                        "--standalone", f"--nproc_per_node={gpu_count}", "--module"])
    else:
        command.extend([interpreter, "-m"])
    command.append("train_scripts.train_ich")
    command.extend([
        "--data-dir", str(data_dir),
        "--metadata-file", args.metadata_file,
        "--img-dir", args.img_dir,
        "--label-columns", args.label_columns,
        "--img-id-column", args.img_id_column,
        "--patient-column", args.patient_column,
        "--split-column", args.split_column,
        "--train-split", args.train_split,
        "--val-split", args.val_split,
        "--epochs", str(args.epochs),
        "--workers", str(args.workers),
        "--img-size", str(args.img_size),
        "--pooling", str(args.pooling),
        "--seed", str(args.seed),
        "--batch-size", str(args.batch_size),
        "--output", str(output_root / "segrdnet_ich" / run_id),
    ])
    if args.consistency is not None:
        # Forward only an explicit choice; --paper-hparams must be able to
        # apply the paper's consistency=on default in the trainer.
        command.extend(["--consistency", args.consistency])
    if args.img_name_column:
        command.extend(["--img-name-column", args.img_name_column])
    if args.val_img_dir:
        command.extend(["--val-img-dir", args.val_img_dir])
    if args.paper_hparams:
        command.append("--paper-hparams")
    if args.optimizer:
        command.extend(["--optimizer", args.optimizer])
    if args.lr is not None:
        command.extend(["--lr", str(args.lr)])
    if args.scheduler:
        command.extend(["--scheduler", args.scheduler])
    if args.ce_weight is not None:
        command.extend(["--ce-weight", str(args.ce_weight)])
    if args.ds_alpha:
        command.extend(["--ds-alpha", args.ds_alpha])
    if args.mse_beta:
        command.extend(["--mse-beta", args.mse_beta])
    if args.encoder_checkpoint:
        command.extend(["--encoder-checkpoint", str(args.encoder_checkpoint)])
    if args.max_train_samples is not None:
        command.extend(["--max-train-samples", str(args.max_train_samples)])
    if args.no_filter_missing:
        command.append("--no-filter-missing")
    if args.resume:
        command.extend(["--resume", args.resume])
    if args.smoke:
        command.append("--smoke")
    # best_model.pth is still saved - the final evaluation and the
    # explanation visualizations both load it.
    command.append("--no-checkpoint")
    if args.tiny_overfit:
        command.extend(["--tiny-overfit", "--tiny-overfit-steps", str(args.tiny_overfit_steps)])
    if args.wandb:
        command.append("--wandb")
        if args.wandb_project:
            command.extend(["--wandb-project", args.wandb_project])
        if args.wandb_entity:
            command.extend(["--wandb-entity", args.wandb_entity])
        if args.wandb_run_name:
            command.extend(["--wandb-run-name", args.wandb_run_name])

    run_name = f"SegRDNet (UNet) ICH pooling={args.pooling} consistency={args.consistency}"
    print("Baseline settings:")
    print("  Model: SegRDNet (UNet) baseline, multi-label ICH (BCE + deep supervision)")
    print(f"  Pooling: {args.pooling}")
    consistency_shown = args.consistency if args.consistency is not None else (
        "on (paper-hparams default)" if args.paper_hparams else "off (trainer default)")
    print(f"  Consistency MSE (Eq. 7): {consistency_shown}")
    if args.paper_hparams:
        print("  Paper hyperparameters: on (SGD, step scheduler, alpha=ce 2 / ds 0,0.5,0.25,0.125, beta 0.5/0.25/0.125)")
    if args.encoder_checkpoint:
        print(f"  Stage-1 encoder checkpoint: {args.encoder_checkpoint}")
    print("  Epochs:", args.epochs)
    print("  Seed:", args.seed)
    print(f"  Data: {Path(args.data_dir) / args.metadata_file}")
    print(f"  Labels: {args.label_columns}")
    print(f"  Patient split column: {args.patient_column}")
    if args.max_train_samples is not None:
        print(f"  Training subset cap: {args.max_train_samples} (positives kept, negatives sampled)")
    print(f"  Target effective batch size: {args.batch_size}")
    print(f"  GPU count: {gpu_count}; training "
          + (f"multi-GPU via DDP ({gpu_count} processes)" if use_ddp else "single-GPU"))
    print("  Rolling checkpoint.pt: disabled (wandb + best_model.pth only)")
    if args.wandb:
        print(f"  wandb: on, project {args.wandb_project}"
              + (f" (entity {args.wandb_entity})" if args.wandb_entity else ""))
    else:
        print("  wandb: off")
    if args.resume:
        print(f"  Resuming from: {args.resume}")
    print(f"  Raw Markdown log: {archive_dir / 'unet.md'}")

    print(f"\n{'=' * 72}\nStarting {run_name}\n{'=' * 72}")
    return_code, output = run_and_archive(
        run_name, command, unet_dir, archive_dir / "unet.md"
    )

    summary_path = archive_dir / "baseline_summary.md"
    with summary_path.open("w", encoding="utf-8") as summary:
        summary.write("# SegRDNet (UNet) RSNA ICH baseline\n\n")
        summary.write(f"- Seed: {args.seed}\n- Epochs: {args.epochs}\n")
        summary.write(f"- Pooling: {args.pooling}\n")
        summary.write(f"- Consistency MSE (Eq. 7): {consistency_shown}\n")
        if args.paper_hparams:
            summary.write("- Paper hyperparameters: on (SGD, step scheduler, alpha=ce 2 / ds 0,0.5,0.25,0.125, beta 0.5/0.25/0.125)\n")
        if args.optimizer:
            summary.write(f"- Optimizer: {args.optimizer}, lr {args.lr}\n")
        if args.encoder_checkpoint:
            summary.write(f"- Stage-1 encoder checkpoint: {args.encoder_checkpoint}\n")
        summary.write(f"- Labels: {args.label_columns}\n")
        summary.write(f"- Data: {Path(args.data_dir) / args.metadata_file}\n")
        if args.max_train_samples is not None:
            summary.write(f"- Training subset cap: {args.max_train_samples}\n")
        summary.write(f"- Rolling checkpoint.pt: disabled (wandb + best_model.pth only)\n")
        summary.write(f"- Network: SegRDNet (RDNet Tiny backbone)\n")
        summary.write(f"- Target effective batch size: {args.batch_size}\n")
        summary.write(f"- wandb: {'on, project ' + args.wandb_project if args.wandb else 'off'}\n")
        if args.resume:
            summary.write(f"- Resumed from: {args.resume}\n\n")
        summary.write("| Model | Exit code | Best validation AUROC (macro) | Raw output |\n")
        summary.write("|---|---:|---:|---|\n")
        summary.write(
            f"| SegRDNet | {return_code} | {extract_best_metric(output)} | [unet.md](unet.md) |\n"
        )

    print(f"\nBaseline summary: {summary_path}")
    return 0 if return_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

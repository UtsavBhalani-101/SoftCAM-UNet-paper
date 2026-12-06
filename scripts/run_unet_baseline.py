#!/usr/bin/env python3
"""Run the SegRDNet (UNet) APTOS baseline and archive raw console output.

Multi-GPU: when more than one GPU is visible, the trainer is launched through
torch.distributed.run (DDP, one process per GPU). SegRDNet's forward hooks are
per-process under DDP, so multi-scale feature extraction stays consistent -
nn.DataParallel would race on the hook target. Pass --no-multi-gpu to keep a
single-GPU run. The trainer caps the per-step batch size and compensates with
gradient accumulation, so the target effective batch size is forwarded as-is.
Each epoch prints a compact summary (loss, eval metrics, val QWK/AUC, recall
by grade, predicted counts, per-epoch confusion matrix). The launcher disables
the rolling checkpoint but keeps the best model; settings are printed at startup.

Run from the project root (or pass --project-root). Set MICCAI_DATA_ROOT or
pass --data-dir.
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
from _run_artifacts import apply_yaml_defaults, prepare_run, write_metrics

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required to determine the available GPU count.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs" / "segrdnet_aptos.yaml")
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("MICCAI_DATA_ROOT"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32, help="Target effective batch size (grad accumulation)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--pooling", default="lse", choices=["lse", "avg"], type=str,
                        help="Spatial pooling of the evidence maps forwarded to the trainer")
    parser.add_argument("--consistency", default="off", choices=["on", "off"], type=str,
                        help="Cross-scale MSE consistency term (paper Eq. 7); deep supervision is always on")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-multi-gpu", action="store_true",
                        help="Force single-GPU training even when multiple GPUs are visible")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: train on 200 images, 2 epochs")
    parser.add_argument("--tiny-overfit", action="store_true",
                        help="Overfit 64 images for N steps and print training accuracy, then exit")
    parser.add_argument("--tiny-overfit-steps", type=int, default=50,
                        help="Optimizer steps for --tiny-overfit (use 200+ for this 58M-param model)")
    # wandb / resume pass-through
    parser.add_argument("--wandb", action="store_true", help="Forward wandb logging to the trainer")
    parser.add_argument("--wandb-project", default="MICCAI", type=str)
    parser.add_argument("--wandb-entity", default=None, type=str)
    parser.add_argument("--wandb-run-name", default=None, type=str)
    parser.add_argument("--resume", default=None, type=str,
                        help="Resume the trainer from checkpoint.pt: file path or its directory")
    apply_yaml_defaults(parser)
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


def extract_best_qwk(output: str) -> str:
    matches = re.findall(r"Best validation QWK:\s*([0-9.]+)\s+at epoch\s+(\d+)", output)
    return f"{matches[-1][0]} (epoch {matches[-1][1]})" if matches else "not found"


def find_unet_script(root: Path) -> Path:
    script = root / "third_party" / "chen_unet" / "train_scripts" / "train_aptos.py"
    if not script.is_file():
        raise SystemExit("Could not locate UNet train_scripts/train_aptos.py under the project root.")
    return script


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    if not args.data_dir:
        raise SystemExit("Set MICCAI_DATA_ROOT or pass --data-dir to the APTOS dataset directory.")
    data_dir = Path(args.data_dir).resolve()
    output_root = (args.output or root / "results").resolve()
    unet_script = find_unet_script(root)
    unet_dir = unet_script.parent.parent

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_ddp = gpu_count > 1 and not args.no_multi_gpu
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = output_root / f"segrdnet_{run_id}"
    log_path = prepare_run(run_dir, {
        "model": "SegRDNet",
        "comparison_task": "aptos_validation",
        "config": args.config,
        "dataset": "APTOS 2019",
        "data_dir": data_dir,
        "epochs": args.epochs,
        "batch_size_target": args.batch_size,
        "workers": args.workers,
        "image_size": args.img_size,
        "pooling": args.pooling,
        "consistency": args.consistency,
        "seed": args.seed,
        "softcam_decoder0": False,
    })

    interpreter = sys.executable or "python"
    command = []
    if use_ddp:
        command.extend([interpreter, "-m", "torch.distributed.run",
                        "--standalone", f"--nproc_per_node={gpu_count}", "--module"])
    else:
        command.extend([interpreter, "-m"])
    command.append("train_scripts.train_aptos")
    command.extend([
        "--data-dir", str(data_dir),
        "--epochs", str(args.epochs),
        "--workers", str(args.workers),
        "--img-size", str(args.img_size),
        "--pooling", str(args.pooling),
        "--consistency", str(args.consistency),
        "--seed", str(args.seed),
        "--batch-size", str(args.batch_size),
        "--output", str(run_dir),
    ])
    if args.resume:
        command.extend(["--resume", args.resume])
    if args.smoke:
        command.append("--smoke")
    # wandb is the only monitoring; no rolling checkpoint.pt is written.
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

    print("Baseline settings:")
    print("  Model: SegRDNet (UNet) baseline, SoftCAM Decoder 0 head disabled")
    print(f"  Pooling: {args.pooling}")
    print(f"  Consistency MSE (Eq. 7): {args.consistency}")
    print("  Epochs:", args.epochs)
    print("  Seed:", args.seed)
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
    print(f"  Run directory: {run_dir}")

    print(f"\n{'=' * 72}\nStarting SegRDNet (UNet)\n{'=' * 72}")
    return_code, output = run_and_archive(
        "SegRDNet (UNet) vanilla", command, unet_dir, log_path
    )
    if return_code == 0:
        figure_log = run_dir / "logs" / "figures.md"
        figure_command = [
            sys.executable, "-m", "train_scripts.visualize_explanations",
            "--lse-checkpoint", str(run_dir / "best_model.pth"),
            "--primary-pooling", args.pooling,
            "--data-dir", str(data_dir),
            "--img-size", str(args.img_size),
            "--num-images", "4",
            "--mode", "maps",
            "--out-dir", str(run_dir / "figures"),
        ]
        figures_code, figures_output = run_and_archive(
            "SegRDNet sample evidence maps", figure_command, unet_dir, figure_log
        )
        output += "\n" + figures_output
        if figures_code != 0:
            return_code = figures_code
    write_metrics(run_dir, "SegRDNet", return_code, output)

    summary_path = run_dir / "baseline_summary.md"
    with summary_path.open("w", encoding="utf-8") as summary:
        summary.write("# SegRDNet (UNet) APTOS baseline\n\n")
        summary.write(f"- Seed: {args.seed}\n- Epochs: {args.epochs}\n")
        summary.write(f"- Pooling: {args.pooling}\n")
        summary.write(f"- Consistency MSE (Eq. 7): {args.consistency}\n")
        summary.write(f"- Rolling checkpoint.pt: disabled (wandb + best_model.pth only)\n")
        summary.write(f"- Network: SegRDNet (RDNet Tiny backbone)\n")
        summary.write(f"- Target effective batch size: {args.batch_size}\n")
        summary.write(f"- wandb: {'on, project ' + args.wandb_project if args.wandb else 'off'}\n")
        if args.resume:
            summary.write(f"- Resumed from: {args.resume}\n")
        summary.write("- SoftCAM Decoder 0 head: disabled (baseline)\n\n")
        summary.write("| Model | Exit code | Best validation QWK | Raw output |\n")
        summary.write("|---|---:|---:|---|\n")
        summary.write(
            f"| SegRDNet | {return_code} | {extract_best_qwk(output)} | [train.md](logs/train.md) |\n"
        )

    print(f"\nBaseline summary: {summary_path}")
    return 0 if return_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the vanilla SoftCAM APTOS baseline and archive raw console output.

Vanilla setup: the SoftCAM APTOS trainer optimizes final-decoder cross-entropy
only and does not add the SoftCAM activation-map L1/L2 penalty. Each epoch
prints a compact summary (loss, eval metrics on a fixed 500-image train subset,
val QWK/AUC, recall by grade, predicted counts, per-epoch confusion matrix, and
activation-map stats), and the full settings incl. the seed are printed at
startup. All raw stdout/stderr is streamed to the notebook and saved as a
Markdown log.

Run from the project root (or pass --project-root). Set MICCAI_DATA_ROOT or
pass --data-dir.
"""

from __future__ import annotations

import math
import os
import re
import shlex
import subprocess
import argparse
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
                        default=Path(__file__).resolve().parents[1] / "configs" / "softcam_aptos.yaml")
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("MICCAI_DATA_ROOT"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32, help="Target effective global batch size")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--softcam-network", default="resnet50")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="Pass the trainer's small-subset sanity mode")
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


def find_softcam_script(root: Path) -> Path:
    script = root / "third_party" / "softcam" / "train_aptos.py"
    if not script.is_file():
        raise SystemExit("Could not locate SoftCAM train_aptos.py under the project root.")
    return script


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    if not args.data_dir:
        raise SystemExit("Set MICCAI_DATA_ROOT or pass --data-dir to the APTOS dataset directory.")
    data_dir = Path(args.data_dir).resolve()
    output_root = (args.output or root / "results").resolve()
    softcam_script = find_softcam_script(root)
    softcam_dir = softcam_script.parent

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    softcam_batch_size = max(1, math.ceil(args.batch_size / max(1, gpu_count)))
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = output_root / f"softcam_{run_id}"
    log_path = prepare_run(run_dir, {
        "model": "SoftCAM",
        "comparison_task": "aptos_validation",
        "config": args.config,
        "dataset": "APTOS 2019",
        "data_dir": data_dir,
        "epochs": args.epochs,
        "batch_size_target": args.batch_size,
        "batch_size_passed_to_trainer": softcam_batch_size,
        "workers": args.workers,
        "image_size": args.img_size,
        "seed": args.seed,
        "network": args.softcam_network,
        "map_regularization": "disabled by APTOS trainer",
    })

    command = [
        sys.executable or "python", "-m", "train_aptos",
        "--data-dir", str(data_dir),
        "--epochs", str(args.epochs),
        "--workers", str(args.workers),
        "--img-size", str(args.img_size),
        "--seed", str(args.seed),
        "--network", args.softcam_network,
        "--batch-size", str(softcam_batch_size),
        "--output", str(run_dir),
    ]
    if args.smoke:
        command.append("--smoke")
    if args.resume:
        command.extend(["--resume", args.resume])
    if args.wandb:
        command.append("--wandb")
        if args.wandb_project:
            command.extend(["--wandb-project", args.wandb_project])
        if args.wandb_entity:
            command.extend(["--wandb-entity", args.wandb_entity])
        if args.wandb_run_name:
            command.extend(["--wandb-run-name", args.wandb_run_name])

    print("Baseline settings:")
    print("  Model: vanilla SoftCAM (no activation-map L1/L2 penalty)")
    print("  Epochs:", args.epochs)
    print("  Seed:", args.seed)
    print(f"  Target effective batch size: {args.batch_size}")
    print(f"  GPU count: {gpu_count}; per-GPU batch argument: {softcam_batch_size}")
    if args.wandb:
        print(f"  wandb: on, project {args.wandb_project}"
              + (f" (entity {args.wandb_entity})" if args.wandb_entity else ""))
    else:
        print("  wandb: off")
    if args.resume:
        print(f"  Resuming from: {args.resume}")
    print(f"  Run directory: {run_dir}")

    print(f"\n{'=' * 72}\nStarting SoftCAM\n{'=' * 72}")
    return_code, output = run_and_archive("SoftCAM vanilla", command, softcam_dir, log_path)
    write_metrics(run_dir, "SoftCAM", return_code, output)

    summary_path = run_dir / "baseline_summary.md"
    with summary_path.open("w", encoding="utf-8") as summary:
        summary.write("# SoftCAM APTOS baseline\n\n")
        summary.write(f"- Seed: {args.seed}\n- Epochs: {args.epochs}\n")
        summary.write(f"- Network: {args.softcam_network}\n")
        summary.write(f"- Target effective batch size: {args.batch_size}\n")
        summary.write(f"- wandb: {'on, project ' + args.wandb_project if args.wandb else 'off'}\n")
        if args.resume:
            summary.write(f"- Resumed from: {args.resume}\n")
        summary.write("- SoftCAM map regularization: disabled (vanilla)\n\n")
        summary.write("| Model | Exit code | Best validation QWK | Raw output |\n")
        summary.write("|---|---:|---:|---|\n")
        summary.write(
            f"| SoftCAM | {return_code} | {extract_best_qwk(output)} | [train.md](logs/train.md) |\n"
        )

    print(f"\nBaseline summary: {summary_path}")
    return 0 if return_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

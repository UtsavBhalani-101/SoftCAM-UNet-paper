#!/usr/bin/env python3
"""Run SoftCAM and SegRDNet APTOS baselines and archive raw console output.

The SoftCAM baseline uses its APTOS trainer, which does not add the SoftCAM
activation-map L1/L2 penalty. The SegRDNet baseline leaves
--use-softcam-decoder0 disabled; its APTOS trainer optimizes final-decoder
cross-entropy only and does not add the returned multi-scale consistency loss.

Run from the project root (or pass --project-root). Set MICCAI_DATA_ROOT or
pass --data-dir. Each run's raw
stdout/stderr is streamed to the notebook and saved as a Markdown log.
"""

from __future__ import annotations

import argparse
import math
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
    raise SystemExit("PyTorch is required to determine the available GPU count.") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs" / "aptos_combined.yaml")
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("MICCAI_DATA_ROOT"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32, help="Target effective global batch size")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--softcam-network", default="resnet50")
    parser.add_argument("--pooling", default="avg", choices=["lse", "avg"])
    parser.add_argument("--consistency", default="off", choices=["on", "off"])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="Pass both trainers' small-subset sanity mode")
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


def find_scripts(root: Path) -> tuple[Path, Path]:
    softcam_script = root / "third_party" / "softcam" / "train_aptos.py"
    unet_script = root / "third_party" / "chen_unet" / "train_scripts" / "train_aptos.py"
    if not softcam_script.is_file():
        raise SystemExit("Could not locate SoftCAM train_aptos.py under the project root.")
    if not unet_script.is_file():
        raise SystemExit("Could not locate UNet train_scripts/train_aptos.py under the project root.")
    return softcam_script, unet_script


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    if not args.data_dir:
        raise SystemExit("Set MICCAI_DATA_ROOT or pass --data-dir to the APTOS dataset directory.")
    data_dir = args.data_dir.resolve()
    output_root = (args.output or root / "results").resolve()
    softcam_script, unet_script = find_scripts(root)
    softcam_dir = softcam_script.parent
    unet_dir = unet_script.parent.parent

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    softcam_batch_size = max(1, math.ceil(args.batch_size / max(1, gpu_count)))
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    group_dir = output_root / f"aptos_baselines_{run_id}"
    softcam_dir = group_dir / "softcam"
    unet_dir = group_dir / "segrdnet"
    softcam_log = prepare_run(softcam_dir, {
        "model": "SoftCAM", "comparison_task": "aptos_validation",
        "dataset": "APTOS 2019", "data_dir": data_dir,
        "config": args.config,
        "epochs": args.epochs, "batch_size_target": args.batch_size,
        "batch_size_passed_to_trainer": softcam_batch_size,
        "workers": args.workers, "image_size": args.img_size, "seed": args.seed,
        "network": args.softcam_network,
        "map_regularization": "disabled by APTOS trainer",
        "smoke": args.smoke,
    })
    unet_log = prepare_run(unet_dir, {
        "model": "SegRDNet", "comparison_task": "aptos_validation",
        "dataset": "APTOS 2019", "data_dir": data_dir,
        "epochs": args.epochs, "batch_size_target": args.batch_size,
        "workers": args.workers, "image_size": args.img_size, "seed": args.seed,
        "config": args.config,
        "pooling": args.pooling, "consistency": args.consistency, "softcam_decoder0": False,
        "smoke": args.smoke,
    })
    softcam_output = str(softcam_dir)
    unet_output = str(unet_dir)

    common = [
        "--data-dir", str(data_dir),
        "--epochs", str(args.epochs),
        "--workers", str(args.workers),
        "--img-size", str(args.img_size),
        "--seed", str(args.seed),
        "--pooling", args.pooling,
        "--consistency", args.consistency,
    ]
    softcam_command = [
        sys.executable, "-m", "train_aptos",
        *common,
        "--network", args.softcam_network,
        "--batch-size", str(softcam_batch_size),
        "--output", softcam_output,
    ]
    unet_command = [
        sys.executable, "-m", "train_scripts.train_aptos",
        *common,
        "--batch-size", str(args.batch_size),
        "--output", unet_output,
    ]
    if args.smoke:
        softcam_command.append("--smoke")
        unet_command.append("--smoke")

    print("Baseline settings:")
    print("  SoftCAM activation-map L1/L2 penalty: disabled by its APTOS trainer")
    print("  SegRDNet multi-scale consistency loss: not added by its APTOS trainer")
    print(f"  Target effective batch size: {args.batch_size}")
    print(f"  GPU count: {gpu_count}; SoftCAM per-GPU batch argument: {softcam_batch_size}")
    print(f"  Run directory: {group_dir}")

    results: list[tuple[str, int, str, Path]] = []
    for label, model, command, cwd, log_path in (
        ("SoftCAM", "SoftCAM", softcam_command, softcam_script.parent, softcam_log),
        ("SegRDNet without consistency loss", "SegRDNet", unet_command, unet_script.parent.parent, unet_log),
    ):
        print(f"\n{'=' * 72}\nStarting {label}\n{'=' * 72}")
        return_code, output = run_and_archive(label, command, cwd, log_path)
        if model == "SegRDNet" and return_code == 0:
            figure_log = unet_dir / "logs" / "figures.md"
            figure_command = [
                sys.executable, "-m", "train_scripts.visualize_explanations",
                "--lse-checkpoint", str(unet_dir / "best_model.pth"),
                "--primary-pooling", args.pooling,
                "--data-dir", str(data_dir),
                "--img-size", str(args.img_size),
                "--num-images", "4",
                "--mode", "maps",
                "--out-dir", str(unet_dir / "figures"),
            ]
            figures_code, figures_output = run_and_archive(
                "SegRDNet sample evidence maps", figure_command,
                unet_script.parent.parent,
                figure_log
            )
            output += "\n" + figures_output
            if figures_code != 0:
                return_code = figures_code
        run_dir = log_path.parent.parent
        write_metrics(run_dir, model, return_code, output)
        results.append((label, return_code, extract_best_qwk(output), log_path))

    summary_path = group_dir / "baseline_summary.md"
    with summary_path.open("w", encoding="utf-8") as summary:
        summary.write("# APTOS baseline comparison\n\n")
        summary.write(f"- Seed: {args.seed}\n- Epochs: {args.epochs}\n")
        summary.write(f"- Target effective batch size: {args.batch_size}\n")
        summary.write("- SoftCAM map regularization: disabled\n")
        summary.write("- SegRDNet consistency loss: disabled\n\n")
        summary.write("| Model | Exit code | Best validation QWK | Raw output |\n")
        summary.write("|---|---:|---:|---|\n")
        for label, return_code, qwk, log_path in results:
            summary.write(f"| {label} | {return_code} | {qwk} | [{log_path.parent.parent.name}/logs/train.md]({log_path.parent.parent.name}/logs/train.md) |\n")

    print(f"\nBaseline summary: {summary_path}")
    return 0 if all(return_code == 0 for _, return_code, _, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the sparse-activation APTOS baseline and archive project-format artifacts.

The target global batch is 32. On 2xT4, each rank processes eight images and
accumulates gradients over two microbatches. Run from the project root with
MICCAI_DATA_ROOT set.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required to launch distributed training.") from exc

from _run_artifacts import prepare_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("MICCAI_DATA_ROOT"))
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "third_party" /
                        "interpretable-sparse-activation" / "configs" / "aptos.yaml")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true",
                        help="Run one epoch on 200 train and 128 validation images using both GPUs.")
    parser.add_argument("--gpus", type=int, default=2,
                        help="Number of Kaggle GPUs to use (default: both T4s).")
    parser.add_argument("--wandb", action="store_true", help="Enable rank-0 Weights & Biases metric logging.")
    parser.add_argument("--wandb-project", default="softcam-unet-paper")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    return parser.parse_args()


def run_and_archive(command: list[str], cwd: Path, log_path: Path, env: dict[str, str]) -> tuple[int, str]:
    header = [
        "# Sparse Activation APTOS raw output", "",
        f"- Started: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Working directory: `{cwd}`",
        f"- Command: `{shlex.join(command)}`", "", "```text",
    ]
    captured: list[str] = []
    with log_path.open("w", encoding="utf-8", newline="") as log_file:
        log_file.write("\n".join(header) + "\n")
        log_file.flush()
        process = subprocess.Popen(
            command, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            captured.append(line)
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
        code = process.wait()
        log_file.write("\n```\n\n")
        log_file.write(f"Exit code: {code}\n")
    return code, "".join(captured)


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    sparse_root = project_root / "third_party" / "interpretable-sparse-activation"
    config = args.config.resolve()
    if not args.data_dir:
        raise SystemExit("Set MICCAI_DATA_ROOT or pass --data-dir to the APTOS dataset root.")
    data_root = args.data_dir.resolve()
    if not (data_root / "train.csv").is_file() or not (data_root / "train_images").is_dir():
        raise SystemExit(f"APTOS root must contain train.csv and train_images/: {data_root}")
    if not config.is_file():
        raise SystemExit(f"Sparse APTOS config not found: {config}")
    if args.wandb and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit(
            "W&B logging was requested, but WANDB_API_KEY is missing from this notebook process. "
            "Load the Kaggle secret, set os.environ['WANDB_API_KEY'], and rerun."
        )
    config_values = yaml.safe_load(config.read_text(encoding="utf-8"))
    train_config = config_values["train"]
    data_config = config_values["data"]
    base_config = config_values["base"]
    target_batch_size = int(train_config["batch_size"])
    micro_batch_size = int(train_config.get("micro_batch_size", target_batch_size))
    workers = int(train_config["num_workers"])
    image_size = int(data_config["input_size"])
    seed = int(base_config["random_seed"])
    if target_batch_size % (micro_batch_size * args.gpus) != 0:
        raise SystemExit("Target batch must be divisible by microbatch size times GPU count.")
    accumulation_steps = target_batch_size // (micro_batch_size * args.gpus)
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if gpu_count < args.gpus:
        raise SystemExit(f"Requested {args.gpus} GPUs, but PyTorch sees {gpu_count}.")

    output_root = (args.output or project_root / "results").resolve()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = output_root / f"sparse_activation_{'smoke_' if args.smoke else ''}{run_id}"
    log_path = prepare_run(run_dir, {
        "model": "Interpretable Sparse Activation",
        "comparison_task": "aptos_validation",
        "dataset": "APTOS 2019",
        "data_dir": str(data_root),
        "config": str(config),
        "epochs": 1 if args.smoke else int(train_config["epochs"]),
        "batch_size_target": target_batch_size,
        "micro_batch_size_per_gpu": micro_batch_size,
        "gradient_accumulation_steps": accumulation_steps,
        "workers": workers,
        "image_size": image_size,
        "seed": seed,
        "gpus": args.gpus,
        "amp": True,
        "pretrained": bool(train_config.get("pretrained", False)),
        "pretrained_note": "Original BagNet33 ImageNet checkpoint endpoint currently returns HTTP 410.",
        "smoke": args.smoke,
        "smoke_train_images": 200 if args.smoke else None,
        "smoke_validation_images": 128 if args.smoke else None,
        "wandb_enabled": args.wandb,
        "wandb_project": args.wandb_project if args.wandb else None,
        "wandb_entity": args.wandb_entity if args.wandb else None,
    })

    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        f"--nproc_per_node={args.gpus}", "main.py",
        "-config", str(config),
    ]
    if args.smoke:
        command.append("--smoke")
    if args.wandb:
        command.extend(["--wandb", "--wandb-project", args.wandb_project])
        if args.wandb_entity:
            command.extend(["--wandb-entity", args.wandb_entity])
        if args.wandb_run_name:
            command.extend(["--wandb-run-name", args.wandb_run_name])
    env = os.environ.copy()
    env.update({
        "MICCAI_DATA_ROOT": str(data_root),
        "MICCAI_SPARSE_RUN_DIR": str(run_dir),
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        # Quiet CUDA stub / TensorFlow-style startup messages from imported dependencies.
        "TF_CPP_MIN_LOG_LEVEL": "3",
        "GLOG_minloglevel": "3",
        "ABSL_MIN_LOG_LEVEL": "3",
    })

    print("Sparse Activation APTOS settings:")
    print(f"  GPUs: {args.gpus} (DDP)")
    print("  Epochs:", 1 if args.smoke else train_config["epochs"])
    print(f"  Target effective batch: {target_batch_size}; local microbatch: {micro_batch_size}/GPU")
    print(f"  Gradient accumulation steps: {accumulation_steps}")
    print(f"  Input size: {image_size}; workers: {workers}; seed: {seed}; AMP: {train_config.get('amp', False)}")
    print("  Initialization: random (pretrained checkpoint URL is unavailable)")
    print(f"  W&B logging: {'enabled' if args.wandb else 'disabled'}")
    print("  Run directory:", run_dir)

    code, output = run_and_archive(command, sparse_root, log_path, env)
    match = re.search(
        r"FINAL:\s*QWK=([0-9.eE+-]+),\s*Acc=([0-9.eE+-]+),\s*AUC=(null|[0-9.eE+-]+)",
        output,
    )
    qwk = float(match.group(1)) if match else None
    accuracy = float(match.group(2)) if match else None
    macro_auc = float(match.group(3)) if match and match.group(3) != 'null' else None
    best_match = re.findall(r"save the best model based on Kappa\. Epoch: (\d+), kappa\. ([0-9.eE+-]+)", output)
    best_epoch = int(best_match[-1][0]) if best_match else None
    best_qwk = float(best_match[-1][1]) if best_match else None
    metrics = {
        "schema_version": 1,
        "model": "Interpretable Sparse Activation",
        "status": "completed" if code == 0 else "failed",
        "exit_code": code,
        "validation": {
            "final_checkpoint": {"qwk": qwk, "accuracy": accuracy, "macro_auc": macro_auc},
            "best_qwk": best_qwk,
            "best_qwk_epoch": best_epoch,
        },
        "paper_reported": {},
        "notes": "Metrics are APTOS validation results. This run uses random initialization because the original BagNet33 checkpoint endpoint is unavailable.",
    }
    detailed_validation_path = run_dir / "aptos_validation_metrics.json"
    if detailed_validation_path.is_file():
        metrics["validation"]["best_qwk_checkpoint_metrics"] = json.loads(
            detailed_validation_path.read_text(encoding="utf-8")
        )
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = [
        "# Sparse Activation APTOS baseline", "",
        f"- Seed: {seed}\n- Epochs: {1 if args.smoke else train_config['epochs']}\n- Input size: {image_size}\n- Target effective batch: {target_batch_size}",
        f"- GPUs: {args.gpus} via DDP; microbatch {micro_batch_size}/GPU; accumulation {accumulation_steps}",
        f"- Initialization: {'pretrained' if train_config.get('pretrained') else 'from scratch'}; original BagNet33 ImageNet checkpoint URL returned HTTP 410.",
        "- DDR lesion evaluation: run separately after reviewing the checkpoint and DDR split.", "",
        "| Model | Exit code | Best validation QWK | Raw output |", "|---|---:|---:|---|",
        f"| Sparse Activation | {code} | {best_qwk if best_qwk is not None else 'not found'} (epoch {best_epoch or 'n/a'}) | [train.md](logs/train.md) |",
    ]
    (run_dir / "baseline_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("Run artifacts:", run_dir)
    return 0 if code == 0 else code


if __name__ == "__main__":
    raise SystemExit(main())

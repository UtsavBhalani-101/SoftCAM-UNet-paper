#!/usr/bin/env python3
"""Train SoftCAM on APTOS, then score its evidence maps against DDR lesion masks.

The primary DDR metric is macro image-level Dice for the union of the four
available lesion masks. SoftCAM's five maps represent DR
grades, not lesion types, so this is an any-lesion localization score.

Example (Kaggle):
  python scripts/run_softcam_aptos_ddr.py \
    --aptos-root /kaggle/input/competitions/aptos2019-blindness-detection \
    --output /kaggle/working/softcam_aptos_ddr \
    --epochs 20 --batch-size 4 --val-batch-size 4

If --ddr-root is omitted, mounted top-level folders under /kaggle/input are
searched for DDR lesion masks. Pass the path explicitly if discovery is
ambiguous or your Kaggle environment uses another mount root.

Use --train-only to create a checkpoint first, then pass --checkpoint to run
DDR evaluation in a separate notebook cell. For evaluation only, omit
--aptos-root. Checkpoint/config/logs and DDR results are kept in output.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOFTCAM_ROOT = ROOT / "third_party" / "softcam"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(SOFTCAM_ROOT))

from _run_artifacts import prepare_run, write_metrics  # noqa: E402
from check_ddr_kaggle import collect_masks, discover, find_image_for  # noqa: E402
from train_aptos import Config, generate_model, get_transforms  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aptos-root", type=Path, default=os.environ.get("MICCAI_DATA_ROOT"),
                        help="APTOS root containing train.csv and train_images/ (training only)")
    parser.add_argument("--ddr-root", type=Path, default=None,
                        help="Mounted DDR root containing images and lesion mask folders")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output run directory (default: results/softcam_aptos_ddr/<timestamp>)")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Existing best_model.pt or checkpoint.pt; skips APTOS training")
    parser.add_argument("--train-only", action="store_true",
                        help="Train and save the checkpoint without running DDR evaluation")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Per-GPU training batch size")
    parser.add_argument("--val-batch-size", type=int, default=4,
                        help="Per-GPU validation batch size")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--network", default="resnet50",
                        choices=["resnet50", "resnet101", "resnet152", "densenet121",
                                 "densenet169", "efficientnet_b0", "efficientnet_b3"])
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda or cpu")
    parser.add_argument("--lesion-threshold", type=float, default=0.5,
                        help="Threshold after per-image max normalization of evidence maps")
    parser.add_argument("--wandb", action="store_true", help="Log APTOS training metrics to Weights & Biases")
    parser.add_argument("--wandb-project", default="MICCAI")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    args = parser.parse_args()
    if args.checkpoint is not None and args.train_only:
        parser.error("--checkpoint and --train-only cannot be used together")
    if args.wandb and args.checkpoint is not None:
        parser.error("--wandb applies to APTOS training; it cannot be used with --checkpoint evaluation only")
    if args.epochs < 1 or args.batch_size < 1 or args.val_batch_size < 1:
        parser.error("epochs and batch sizes must be positive")
    if not 0.0 < args.lesion_threshold <= 1.0:
        parser.error("--lesion-threshold must be in (0, 1]")
    return args


def resolve_aptos_root(explicit: Path | None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.append(Path("/kaggle/input/competitions/aptos2019-blindness-detection"))
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if (candidate / "train.csv").is_file() and (candidate / "train_images").is_dir():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not find APTOS train.csv and train_images. Pass --aptos-root "
        f"or set MICCAI_DATA_ROOT. Checked: {searched}"
    )


def resolve_ddr_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        layout = discover(str(root))
        masks = collect_masks(layout["mask_dirs"])
        if not any(per_image for per_image in masks.values()):
            raise FileNotFoundError(f"No DDR lesion masks found under --ddr-root {root}")
        return root

    input_root = Path("/kaggle/input")
    if not input_root.is_dir():
        raise FileNotFoundError("/kaggle/input is unavailable; pass --ddr-root explicitly")
    candidates: list[tuple[int, int, Path]] = []
    for root in input_root.iterdir():
        if not root.is_dir():
            continue
        try:
            layout = discover(str(root))
            masks = collect_masks(layout["mask_dirs"])
        except (OSError, PermissionError):
            continue
        image_ids: set[str] = set()
        mask_count = 0
        for per_image in masks.values():
            image_ids.update(per_image)
            mask_count += sum(len(paths) for paths in per_image.values())
        if image_ids and mask_count and layout["image_dirs"]:
            candidates.append((len(image_ids), mask_count, root.resolve()))

    if not candidates:
        raise FileNotFoundError(
            "Could not discover DDR lesion masks under /kaggle/input. "
            "Pass --ddr-root with the mounted DDR dataset directory."
        )
    candidates.sort(reverse=True)
    if len(candidates) > 1 and candidates[0][:2] == candidates[1][:2]:
        roots = ", ".join(str(item[2]) for item in candidates if item[:2] == candidates[0][:2])
        raise RuntimeError(f"DDR discovery is ambiguous between {roots}; pass --ddr-root explicitly")
    print(
        f"Auto-discovered DDR root {candidates[0][2]} "
        f"({candidates[0][0]} annotated image IDs, {candidates[0][1]} mask files)"
    )
    return candidates[0][2]


def run_training(args: argparse.Namespace, run_dir: Path) -> tuple[Path, int, str]:
    if args.checkpoint is not None:
        checkpoint = args.checkpoint.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint, 0, "Training skipped; using the supplied checkpoint.\n"

    run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", "-m", "train_aptos",
        "--data-dir", str(Path(args.aptos_root).resolve()),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--val-batch-size", str(args.val_batch_size),
        "--workers", str(args.workers),
        "--img-size", str(args.img_size),
        "--seed", str(args.seed),
        "--network", args.network,
        "--output", str(run_dir),
    ]
    if args.wandb:
        command.append("--wandb")
        command.extend(["--wandb-project", args.wandb_project])
        if args.wandb_entity:
            command.extend(["--wandb-entity", args.wandb_entity])
        if args.wandb_run_name:
            command.extend(["--wandb-run-name", args.wandb_run_name])
    log_path = run_dir / "logs" / "train.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# SoftCAM APTOS training", "", f"Command: `{' '.join(command)}`", "", "```text"]
    output_parts: list[str] = []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8") as log:
        log.write("\n".join(lines) + "\n")
        process = subprocess.Popen(
            command, cwd=SOFTCAM_ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            output_parts.append(line)
        return_code = process.wait()
        log.write("\n```\n\nExit code: " + str(return_code) + "\n")

    output = "".join(output_parts)
    write_metrics(run_dir, "SoftCAM", return_code, output)
    # Use the validation-selected model for evaluation; checkpoint.pt is the
    # rolling resume state from the last epoch.
    checkpoint = run_dir / "best_model.pt"
    if return_code != 0:
        raise RuntimeError(f"APTOS training failed with exit code {return_code}; see {log_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Training exited successfully but best model is missing: {checkpoint}")
    return checkpoint, return_code, output


def build_evaluation_model(checkpoint_path: Path, args: argparse.Namespace):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model" in payload:
        state_dict = payload["model"]
        saved_config = payload.get("config", {})
    else:
        # best_model.pt from train_aptos.py is a plain state_dict.
        state_dict = payload
        saved_config = {}
    if saved_config.get("conv_cls", True) is not True:
        raise ValueError("This checkpoint has no spatial SoftCAM maps (conv_cls is false).")
    if int(saved_config.get("num_classes", 5)) != 5:
        raise ValueError("DDR evaluation expects the five APTOS grade-evidence channels.")

    network = saved_config.get("network", args.network)
    img_size = int(saved_config.get("img_size", args.img_size))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_args = SimpleNamespace(
        data_dir="", train_csv="train.csv", test_csv="test.csv",
        train_img_dir="train_images", test_img_dir="test_images", img_size=img_size,
        batch_size=1, val_batch_size=1, workers=0, num_classes=5,
        network=network, pretrained=False, conv_cls=True, loss="ce", epochs=1,
        lr=1e-4, weight_decay=0.0, optimizer="adamw", scheduler="cosine",
        mixup=0.0, cutmix=0.0, label_smoothing=0.0, grad_clip=1.0,
        log_interval=1, output="", generate_heatmaps=False, smoke=False,
        tiny_overfit=False,
    )
    cfg = Config(model_args)
    cfg.device = device
    model = generate_model(cfg)
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, device, img_size, network


def load_union_mask(mask_paths: list[str], shape: tuple[int, int]) -> np.ndarray:
    union = np.zeros(shape, dtype=bool)
    for path in mask_paths:
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L")) > 0
        if mask.shape != shape:
            mask = np.asarray(
                Image.fromarray(mask.astype(np.uint8) * 255).resize(
                    (shape[1], shape[0]), Image.Resampling.NEAREST
                )
            ) > 0
        union |= mask
    return union


@torch.inference_mode()
def evaluate_ddr(checkpoint_path: Path, ddr_root: Path, run_dir: Path,
                 args: argparse.Namespace) -> dict[str, Any]:
    model, device, img_size, network = build_evaluation_model(checkpoint_path, args)
    discovered = discover(str(ddr_root.resolve()))
    masks_by_type = collect_masks(discovered["mask_dirs"])
    image_ids: set[str] = set()
    for per_image in masks_by_type.values():
        image_ids.update(per_image)
    if not image_ids:
        raise RuntimeError("No DDR lesion masks found; check --ddr-root and mounted dataset layout.")

    transform = get_transforms(img_size=img_size, mode="val")
    per_image_rows: list[dict[str, Any]] = []
    skipped_no_positive = 0
    empty_target_false_positives = 0
    empty_target_images = 0
    total_intersection = 0
    total_predicted = 0
    total_ground_truth = 0
    missing_images: list[str] = []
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
            tensor = transform(image).unsqueeze(0).to(device)
        target = load_union_mask(mask_paths, original_size)

        result = model(tensor)
        if not isinstance(result, (tuple, list)) or len(result) < 2:
            raise RuntimeError("SoftCAM model did not return (grade logits, spatial evidence maps).")
        logits, evidence = result[0], result[1]
        if evidence.ndim != 4 or evidence.shape[1] != 5:
            raise RuntimeError(f"Expected evidence maps [1, 5, h, w], got {tuple(evidence.shape)}")
        # SoftCAM channels are DR grades. Weight positive grades by their
        # predicted class probabilities to form one any-DR evidence map.
        grade_weights = torch.softmax(logits, dim=1)[:, 1:]
        any_dr_map = (F.relu(evidence[:, 1:]) * grade_weights[:, :, None, None]).sum(dim=1, keepdim=True)
        resized_map = F.interpolate(any_dr_map, size=original_size, mode="bilinear", align_corners=False)
        scores = resized_map[0, 0].float().cpu().numpy()
        max_score = float(scores.max()) if scores.size else 0.0
        if max_score > 0:
            scores = scores / max_score
        prediction = scores >= args.lesion_threshold
        positive_pixels = int(target.sum())
        predicted_pixels = int(prediction.sum())
        intersection = int(np.logical_and(prediction, target).sum())
        total_intersection += intersection
        total_predicted += predicted_pixels
        total_ground_truth += positive_pixels
        if positive_pixels:
            dice = float(2 * intersection / (predicted_pixels + positive_pixels))
        else:
            dice = None
            skipped_no_positive += 1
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

    evaluated = [row["any_lesion_dice"] for row in per_image_rows
                 if row["any_lesion_dice"] is not None]
    if not evaluated:
        raise RuntimeError("No matched DDR images had positive lesion pixels; cannot calculate image Dice.")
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
            "probability-weighted positive-grade SoftCAM evidence map with the union of all available "
            "DDR lesion masks. The reported score is the unweighted mean over images with at least one "
            "positive mask pixel."
        ),
        "interpretation": (
            "Any-lesion evidence localization only. The model channels encode DR grades, not lesion types; "
            "this is not DR grading accuracy or lesion-type classification."
        ),
        "checkpoint": str(checkpoint_path.resolve()),
        "ddr_root": str(ddr_root.resolve()),
        "network": network,
        "input_size": img_size,
        "annotated_image_ids": len(image_ids),
        "matched_images": len(per_image_rows),
        "images_scored": len(evaluated),
        "images_without_positive_pixels_skipped": skipped_no_positive,
        "empty_target_images_with_false_positive_map": empty_target_false_positives,
        "empty_target_false_positive_rate": (
            empty_target_false_positives / empty_target_images if empty_target_images else None
        ),
        "lesion_threshold_after_per_image_max_normalization": args.lesion_threshold,
        "missing_images": missing_images,
        "device": str(device),
        "threshold_tuning": "none; fixed threshold applied identically to all models",
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "ddr_lesion_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    with (run_dir / "ddr_lesion_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_image_rows[0]))
        writer.writeheader()
        writer.writerows(per_image_rows)

    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {
        "schema_version": 1, "model": "SoftCAM", "status": "evaluation_only", "validation": {}
    }
    metrics["ddr_lesion_localization"] = result
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = run_dir / "ddr_lesion_summary.md"
    summary.write_text(
        "# SoftCAM DDR lesion-map evaluation\n\n"
        f"- Checkpoint: `{checkpoint_path.resolve()}`\n"
        f"- Annotated image IDs: {result['annotated_image_ids']}\n"
        f"- Matched images: {result['matched_images']}\n"
        f"- Images scored: {result['images_scored']}\n"
        f"- Macro image Dice, any lesion: {result['score']:.6f}\n"
        f"- Global micro Dice: {result['global_micro_dice']:.6f}\n"
        f"- Fixed normalized-map threshold: {result['lesion_threshold_after_per_image_max_normalization']:.3f}\n\n"
        f"{result['definition']}\n\n{result['interpretation']}\n",
        encoding="utf-8",
    )
    return result


def main() -> int:
    args = parse_args()
    if args.checkpoint is None:
        args.aptos_root = resolve_aptos_root(args.aptos_root)
    ddr_root = None if args.train_only else resolve_ddr_root(args.ddr_root)
    run_dir = (args.output or ROOT / "results" / "softcam_aptos_ddr" /
               datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    config = {
        "model": "SoftCAM", "training_dataset": "APTOS 2019",
        "evaluation_dataset": "DDR lesion-annotated subset",
        "epochs": args.epochs if args.checkpoint is None else None,
        "batch_size_per_gpu": args.batch_size if args.checkpoint is None else None,
        "validation_batch_size_per_gpu": args.val_batch_size if args.checkpoint is None else None,
        "workers": args.workers if args.checkpoint is None else None,
        "image_size": args.img_size, "seed": args.seed if args.checkpoint is None else None,
        "network": args.network, "checkpoint_input": str(args.checkpoint) if args.checkpoint else None,
        "ddr_root": str(ddr_root) if ddr_root else None,
        "lesion_score": "macro image-level Dice against union of four DDR lesion masks",
        "lesion_threshold": args.lesion_threshold,
        "wandb": args.wandb,
        "wandb_project": args.wandb_project if args.wandb else None,
        "wandb_entity": args.wandb_entity if args.wandb else None,
        "wandb_run_name": args.wandb_run_name if args.wandb else None,
    }
    if not (run_dir / "config.json").exists():
        prepare_run(run_dir, config)
    checkpoint, _, _ = run_training(args, run_dir)
    if args.train_only:
        print(f"\nAPTOS training complete; selected checkpoint: {checkpoint}")
        print(f"Run directory: {run_dir}")
        return 0
    result = evaluate_ddr(checkpoint, ddr_root, run_dir, args)
    print(f"\nDDR any-lesion macro image Dice: {result['score']:.6f}")
    print(f"DDR summary: {run_dir / 'ddr_lesion_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

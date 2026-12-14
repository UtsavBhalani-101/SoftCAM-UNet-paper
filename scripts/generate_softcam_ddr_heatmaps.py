#!/usr/bin/env python3
"""Save predicted-grade SoftCAM heatmaps on DDR images with lesion outlines.

DDR masks are used only to choose annotated examples and draw the outline in
the visualization. The model heatmap is computed from the DDR image and the
trained checkpoint alone: ReLU of the evidence channel for the predicted grade.

Example (Kaggle):
  python scripts/generate_softcam_ddr_heatmaps.py \
    --checkpoint /kaggle/input/datasets/<run>/best_model.pt \
    --ddr-root /kaggle/input/datasets/<ddr-folder> \
    --out-dir /kaggle/working/softcam_ddr_heatmaps --n-images 6
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOFTCAM_ROOT = ROOT / "third_party" / "softcam"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(SOFTCAM_ROOT))

from check_ddr_kaggle import collect_masks, discover, find_image_for  # noqa: E402
from train_aptos import Config, generate_model, get_transforms  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="SoftCAM best_model.pt or checkpoint.pt")
    parser.add_argument("--ddr-root", type=Path, required=True,
                        help="DDR root containing fundus images and lesion masks")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Writable output directory for overlays and CSV")
    parser.add_argument("--network", default="resnet50")
    parser.add_argument("--img-size", type=int, default=512,
                        help="Training input size; overridden by checkpoint metadata when available")
    parser.add_argument("--n-images", type=int, default=6,
                        help="Images to save; with --cover-all-grades, this is the maximum per predicted grade")
    parser.add_argument("--cover-all-grades", action="store_true",
                        help="Stratify examples across predicted grades 0-4; requires a first inference pass over DDR")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-side", type=int, default=1200,
                        help="Maximum output panel width/height in pixels")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.n_images < 1 or args.img_size < 1 or args.max_side < 1:
        parser.error("--n-images, --img-size, and --max-side must be positive")
    return args


def load_model(checkpoint_path: Path, args: argparse.Namespace):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model" in payload:
        state_dict = payload["model"]
        saved_config = payload.get("config", {})
    else:
        state_dict = payload
        saved_config = {}

    network = saved_config.get("network", args.network)
    img_size = int(saved_config.get("img_size", args.img_size))
    if saved_config.get("conv_cls", True) is not True:
        raise ValueError("The checkpoint has no spatial SoftCAM evidence maps (conv_cls is false).")
    if int(saved_config.get("num_classes", 5)) != 5:
        raise ValueError("Expected a five-grade APTOS SoftCAM checkpoint.")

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
    return model, device, network, img_size


def union_mask(mask_paths: list[str], size: tuple[int, int]) -> np.ndarray:
    height, width = size
    combined = np.zeros((height, width), dtype=bool)
    for path in mask_paths:
        with Image.open(path) as mask_image:
            mask = np.asarray(mask_image.convert("L")) > 0
        if mask.shape != (height, width):
            mask = np.asarray(
                Image.fromarray(mask.astype(np.uint8) * 255).resize(
                    (width, height), Image.Resampling.NEAREST
                )
            ) > 0
        combined |= mask
    return combined


def resize_panel(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image
    return cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def add_title(image: np.ndarray, title: str) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 34), (0, 0, 0), thickness=-1)
    cv2.putText(result, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def predict_grade(model, transform, image_path: str, device: torch.device) -> int:
    with Image.open(image_path) as source:
        input_tensor = transform(source.convert("RGB")).unsqueeze(0).to(device)
    output = model(input_tensor)
    if not isinstance(output, (tuple, list)) or len(output) < 2:
        raise RuntimeError("Model did not return logits and spatial evidence maps.")
    logits, evidence = output[0], output[1]
    if evidence.ndim != 4 or evidence.shape[1] != 5:
        raise RuntimeError(f"Expected [1, 5, h, w] evidence maps; got {tuple(evidence.shape)}")
    return int(logits.argmax(dim=1).item())


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    ddr_root = args.ddr_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not ddr_root.is_dir():
        raise NotADirectoryError(f"DDR root not found: {ddr_root}")

    model, device, network, img_size = load_model(checkpoint_path, args)
    layout = discover(str(ddr_root))
    masks = collect_masks(layout["mask_dirs"])
    per_image_masks: dict[str, list[str]] = {}
    for lesion_type in masks:
        for image_id, paths in masks[lesion_type].items():
            per_image_masks.setdefault(image_id, []).extend(paths)

    transform = get_transforms(img_size=img_size, mode="val")
    candidates = []
    for image_id in sorted(per_image_masks):
        image_path = find_image_for(image_id, layout["image_dirs"])
        if image_path is None:
            continue
        with Image.open(image_path) as source:
            original_size = (source.height, source.width)
        gt_mask = union_mask(per_image_masks[image_id], original_size)
        if gt_mask.any():
            candidates.append((image_id, image_path, per_image_masks[image_id]))

    if not candidates:
        raise RuntimeError("No matched DDR fundus images with positive lesion-mask pixels were found.")

    if args.cover_all_grades:
        by_predicted_grade: dict[int, list[tuple[str, str, list[str]]]] = {
            grade: [] for grade in range(5)
        }
        for index, candidate in enumerate(candidates, start=1):
            image_id, image_path, _ = candidate
            grade = predict_grade(model, transform, image_path, device)
            by_predicted_grade[grade].append(candidate)
            if index % 100 == 0 or index == len(candidates):
                print(f"Grade selection inference: {index}/{len(candidates)} annotated images")
        rng = random.Random(args.seed)
        selected: list[tuple[int, tuple[str, str, list[str]]]] = []
        for grade in range(5):
            grade_candidates = by_predicted_grade[grade]
            rng.shuffle(grade_candidates)
            selected.extend((grade, item) for item in grade_candidates[:args.n_images])
        print("Eligible DDR images by predicted grade:", {
            grade: len(by_predicted_grade[grade]) for grade in range(5)
        })
        print("Selected images by predicted grade:", {
            grade: min(len(by_predicted_grade[grade]), args.n_images) for grade in range(5)
        })
    else:
        random.Random(args.seed).shuffle(candidates)
        selected = [(None, item) for item in candidates[:args.n_images]]

    overlay_dir = out_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for expected_grade, (image_id, image_path, image_mask_paths) in selected:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            original = np.asarray(image)
            input_tensor = transform(image).unsqueeze(0).to(device)
        gt_mask = union_mask(image_mask_paths, original.shape[:2])
        output = model(input_tensor)
        if not isinstance(output, (tuple, list)) or len(output) < 2:
            raise RuntimeError("Model did not return logits and spatial evidence maps.")
        logits, evidence = output[0], output[1]
        if evidence.ndim != 4 or evidence.shape[1] != 5:
            raise RuntimeError(f"Expected [1, 5, h, w] evidence maps; got {tuple(evidence.shape)}")

        # The heatmap is model-only: use the predicted grade's channel and its
        # positive evidence. DDR masks are only drawn afterward as an outline.
        predicted_grade = int(logits.argmax(dim=1).item())
        if expected_grade is not None and predicted_grade != expected_grade:
            raise RuntimeError(
                f"Model prediction changed for {image_id}: {expected_grade} vs {predicted_grade}"
            )
        heatmap = F.relu(evidence[0, predicted_grade]).unsqueeze(0).unsqueeze(0)
        heatmap = F.interpolate(
            heatmap, size=original.shape[:2], mode="bilinear", align_corners=False
        )[0, 0].float().cpu().numpy()
        maximum = float(heatmap.max())
        if maximum > 0:
            heatmap = heatmap / maximum
        heatmap_u8 = np.clip(heatmap * 255, 0, 255).astype(np.uint8)

        color_map = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)
        blended = cv2.addWeighted(original, 0.58, color_map, 0.42, 0)

        contours, _ = cv2.findContours(
            gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(blended, contours, -1, (0, 255, 0), thickness=2)

        mask_panel = np.where(gt_mask[..., None], np.array([255, 255, 255], dtype=np.uint8), 0)
        original_panel = add_title(resize_panel(original, args.max_side), "DDR fundus image")
        overlay_panel = add_title(
            resize_panel(blended, args.max_side),
            f"Predicted grade {predicted_grade}: positive evidence + lesion outline",
        )
        mask_panel = add_title(resize_panel(mask_panel, args.max_side), "DDR union lesion mask")
        panel_height = min(original_panel.shape[0], overlay_panel.shape[0], mask_panel.shape[0])
        panels = [
            cv2.resize(panel, (panel.shape[1], panel_height), interpolation=cv2.INTER_AREA)
            for panel in (original_panel, overlay_panel, mask_panel)
        ]
        figure = np.concatenate(panels, axis=1)
        filename = f"{image_id}_pred_grade_{predicted_grade}.png"
        output_path = overlay_dir / filename
        Image.fromarray(figure).save(output_path)
        rows.append({
            "image_id": image_id,
            "image_path": image_path,
            "predicted_grade": predicted_grade,
            "channel_rule": "predicted grade channel; ReLU positive evidence",
            "mask_count": len(image_mask_paths),
            "mask_positive_pixels": int(gt_mask.sum()),
            "visualization": str(output_path),
        })
        print(f"Saved {output_path}")

    with (out_dir / "heatmap_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} DDR heatmap overlays in {overlay_dir}")
    print("Channel rule: predicted-grade evidence channel, positive part only.")
    grade_counts = {grade: sum(row["predicted_grade"] == grade for row in rows) for grade in range(5)}
    print("Generated images by predicted grade:", grade_counts)
    print("DDR masks were used only for the displayed outlines, not to generate heatmaps.")
    print(f"Device: {device}; model: {network}; input size: {img_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

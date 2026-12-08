#!/usr/bin/env python3
"""Evaluate a trained SegRDNet checkpoint against prepared BHSD masks.

BHSD input is expected as paired three-channel PNG slices under ``images/``
and encoded label PNGs under ``labels/``, with matching relative filenames.
The script calibrates image-level subtype gates on the RSNA validation split
unless explicit class thresholds are supplied. It never trains or changes a
checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parents[1]
CHEN_ROOT = ROOT / "third_party" / "chen_unet"
sys.path.insert(0, str(CHEN_ROOT))
sys.path.insert(0, str(ROOT))

from src.evaluation.bhsd_dice import (  # noqa: E402
    BHSD_CODE_BY_LABEL,
    CHEN_UPSTREAM_CODE_BY_LABEL,
    MODEL_LABELS,
    PAPER_MASK_THRESHOLDS,
    SUBTYPES,
    add_dice_counts,
    decode_bhsd_mask,
    dice_results,
    make_bhsd_prediction,
    resize_evidence_maps,
    subtype_channel_indices,
    empty_dice_counts,
)
from models import model_segrdnet as model_module  # noqa: E402


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
REPORT_DICE_KEYS = {
    "normal": "normal",
    "intraparenchymal": "iph",
    "intraventricular": "ivh",
    "subarachnoid": "sah",
    "subdural": "sdh",
    "epidural": "edh",
}


def parse_named_thresholds(raw: str, expected: tuple[str, ...], option: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in raw.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"{option} entries must be label=value: {item!r}")
        key, value = item.split("=", 1)
        key = key.strip().lower()
        if key not in expected:
            raise argparse.ArgumentTypeError(f"Unknown {option} label {key!r}; expected {expected}")
        try:
            result[key] = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid {option} value: {item!r}") from exc
    missing = set(expected) - set(result)
    if missing:
        raise argparse.ArgumentTypeError(f"{option} missing labels: {sorted(missing)}")
    return result


def parse_mask_code_map(raw: str) -> dict[str, int]:
    if raw.strip().lower() == "official":
        return dict(BHSD_CODE_BY_LABEL)
    if raw.strip().lower() == "chen_upstream":
        return dict(CHEN_UPSTREAM_CODE_BY_LABEL)
    values: dict[str, int] = {}
    for item in raw.split(","):
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"Mask-code entries must be label=id: {item!r}")
        key, value = item.split("=", 1)
        key = key.strip().lower()
        if key not in SUBTYPES:
            raise argparse.ArgumentTypeError(f"Unknown mask subtype {key!r}; expected {SUBTYPES}")
        try:
            values[key] = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid mask class ID: {item!r}") from exc
    if set(values) != set(SUBTYPES):
        raise argparse.ArgumentTypeError(f"Mask-code map must define all labels: {SUBTYPES}")
    if set(values.values()) != {1, 2, 3, 4, 5}:
        raise argparse.ArgumentTypeError("Mask subtype IDs must be unique and cover 1..5; 0 is background")
    return {"normal": 0, **values}


def load_split_case_ids(path: Path, split_name: str) -> set[str]:
    """Read one split's case IDs from the official BHSD dataset.json or a CSV.

    CSVs (e.g. the frozen bhsd_tuning_scans.csv / bhsd_test_scans.csv) must
    carry a case-id column (scan_id/case_id/case/series_id); values may carry
    a .nii/.nii.gz suffix, which is stripped to match the prepared case folder
    names.
    """
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        id_column = next(
            (c for c in ("scan_id", "case_id", "case", "series_id") if c in frame.columns),
            None,
        )
        if id_column is None:
            raise SystemExit(
                f"{path} has no case-id column (tried scan_id/case_id/case/series_id); "
                f"available: {list(frame.columns)}"
            )
        ids = frame[id_column].dropna().astype(str)
        ids = ids[ids != ""]
        case_ids = {
            value.removesuffix(".nii.gz").removesuffix(".nii") for value in ids
        }
        if not case_ids:
            raise SystemExit(f"{path} contains no case IDs in column '{id_column}'")
        return case_ids
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = data.get(split_name) if isinstance(data, dict) else None
    if not isinstance(ids, list) or not ids:
        raise SystemExit(
            f"{path} does not contain a non-empty '{split_name}' case list"
        )
    return {str(case_id) for case_id in ids}


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def resolve_image(img_dir: Path, row: pd.Series, id_column: str,
                  name_column: str | None = None) -> Path:
    name = str(row[name_column] if name_column else row[id_column])
    candidate = Path(name)
    if name_column and candidate.is_absolute():
        choices = [candidate]
    elif name_column and candidate.suffix:
        choices = [img_dir / candidate]
    else:
        choices = [img_dir / f"{name}{ext}" for ext in IMAGE_EXTENSIONS]
    for path in choices:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No image for {name!r} under {img_dir}")


def image_transform(img_size: int) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size), antialias=False),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


class CalibrationDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, image_dir: Path, img_id_column: str,
                 label_columns: tuple[str, ...], img_name_column: str | None,
                 img_size: int):
        self.rows = rows.reset_index(drop=True)
        self.image_dir = image_dir
        self.img_id_column = img_id_column
        self.label_columns = label_columns
        self.img_name_column = img_name_column
        self.transform = image_transform(img_size)
        self.paths = [resolve_image(image_dir, row, img_id_column, img_name_column)
                      for _, row in self.rows.iterrows()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        labels = torch.tensor([float(row[col]) for col in self.label_columns], dtype=torch.float32)
        return tensor, labels


class BHSDDataset(Dataset):
    def __init__(self, image_root: Path, mask_root: Path, img_size: int):
        self.image_root = image_root
        self.mask_root = mask_root
        image_paths = sorted(path for path in image_root.rglob("*.png") if path.is_file())
        if not image_paths:
            raise FileNotFoundError(f"No PNG slices found under {image_root}")
        self.pairs: list[tuple[Path, Path, str]] = []
        missing_masks = []
        for image_path in image_paths:
            relative = image_path.relative_to(image_root)
            mask_path = mask_root / relative
            if not mask_path.is_file():
                missing_masks.append(str(relative))
                continue
            self.pairs.append((image_path, mask_path, relative.as_posix()))
        if missing_masks:
            preview = ", ".join(missing_masks[:5])
            raise FileNotFoundError(
                f"{len(missing_masks)} BHSD image slices have no same-name mask under "
                f"{mask_root}; examples: {preview}"
            )
        self.transform = image_transform(img_size)
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        image_path, mask_path, relative = self.pairs[index]
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        with Image.open(mask_path) as mask_image:
            mask_image = mask_image.convert("L").resize(
                (self.img_size, self.img_size), resample=Image.Resampling.NEAREST
            )
            mask = decode_bhsd_mask(np.asarray(mask_image))
        return tensor, torch.from_numpy(mask.astype(np.int64)), relative


def load_model(checkpoint: Path, pooling: str, device: torch.device) -> torch.nn.Module:
    # The checkpoint contains the complete trained backbone. Disable timm's
    # constructor-time ImageNet download; load the exact run weights below.
    original_create_model = model_module.create_model

    def create_without_pretrained(*args: Any, **kwargs: Any):
        kwargs["pretrained"] = False
        return original_create_model(*args, **kwargs)

    model_module.create_model = create_without_pretrained
    try:
        model = model_module.SegRDNet(
            embedding_dim=1024, num_classes=len(MODEL_LABELS), pooling=pooling
        )
    finally:
        model_module.create_model = original_create_model

    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict):
        for key in ("model", "state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint structure: {checkpoint}")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


class ClassNet(torch.nn.Module):
    """Wrapper from the paper's demo: forward returns one class logit."""

    def __init__(self, model: torch.nn.Module, index: int = 0):
        super().__init__()
        self.model = model
        self.index = index

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        final = self.model(x, eval_mode=True)
        return final[:, self.index]


class SelectedLogitTarget:
    """Target on the already-selected class logit of ClassNet."""

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        return model_output.sum()


class FC3MapExtractor:
    """Forward-only evidence maps: hook the fc3 pre-LSE per-class scores (128x128)."""

    source = "fc3_pre_lse"

    def __init__(self, model: torch.nn.Module):
        self.model = model

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        captured: dict[str, torch.Tensor] = {}
        hook = self.model.fc3.register_forward_hook(
            lambda _module, _inputs, output: captured.__setitem__("map", output)
        )
        try:
            with torch.no_grad():
                logits = self.model(images, eval_mode=True)
        finally:
            hook.remove()
        if "map" not in captured:
            raise RuntimeError("SegRDNet fc3 evidence-map hook did not run")
        return logits, captured["map"]


class GradCAMMapExtractor:
    """Paper-protocol heatmaps: Grad-CAM at ``lse3.check`` (Algorithm 1's Grad-CAM(I)).

    One Grad-CAM pass per subtype per batch; the 'any' channel stays zero
    because masks only use subtype channels and class gates read the logits.
    """

    source = "gradcam_lse3_check"

    def __init__(self, model: torch.nn.Module, model_labels: tuple[str, ...]):
        try:
            from pytorch_grad_cam import GradCAM
        except ImportError as exc:
            raise SystemExit(
                "--heatmap-source gradcam requires pytorch-grad-cam: pip install pytorch-grad-cam"
            ) from exc
        self.model = model
        self.channel_by_label = subtype_channel_indices(model_labels)
        self.cam = GradCAM(
            model=ClassNet(model),
            target_layers=[model.lse3.check],
        )

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            logits = self.model(images, eval_mode=True)
        batch, _, height, width = images.shape
        maps = torch.zeros(batch, len(MODEL_LABELS), height, width, device=images.device)
        try:
            for label, channel in self.channel_by_label.items():
                grayscale = self.cam(
                    input_tensor=images,
                    targets=[SelectedLogitTarget() for _ in range(batch)],
                )
                maps[:, channel] = torch.from_numpy(grayscale).to(images.device)
        finally:
            self.cam.activations_and_grads.release()
        return logits, maps


def calibrate_class_thresholds(extractor, loader: DataLoader,
                               device: torch.device,
                               model_labels: tuple[str, ...],
                               allow_unstable: bool) -> tuple[dict[str, float], dict[str, int]]:
    probs_all, targets_all = [], []
    for images, targets in loader:
        logits, _ = extractor(images.to(device, non_blocking=True))
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
        targets_all.append(targets.numpy())
    probabilities = np.concatenate(probs_all, axis=0)
    targets = np.concatenate(targets_all, axis=0)

    channel_by_label = subtype_channel_indices(model_labels)
    thresholds: dict[str, float] = {}
    positive_counts: dict[str, int] = {}
    for label in SUBTYPES:
        class_index = channel_by_label[label]
        truth = targets[:, class_index].astype(np.int64)
        positives = int(truth.sum())
        negatives = int(len(truth) - positives)
        positive_counts[label] = positives
        if positives == 0 or negatives == 0:
            raise ValueError(
                f"Cannot calibrate {label} threshold: validation split has "
                f"{positives} positives and {negatives} negatives"
            )
        if positives < 10 and not allow_unstable:
            raise SystemExit(
                f"Only {positives} RSNA validation positives for {label}; its "
                "Youden-J threshold is unstable. Use a larger calibration split, "
                "pass explicit --class-thresholds, or rerun with "
                "--allow-unstable-thresholds to accept the unstable threshold."
            )
        fpr, tpr, candidates = roc_curve(truth, probabilities[:, class_index])
        threshold = float(candidates[int(np.argmax(tpr - fpr))])
        thresholds[label] = threshold if np.isfinite(threshold) else 0.5
    return thresholds, positive_counts


def scaled_map_bins(maps: torch.Tensor, model_labels: tuple[str, ...]) -> torch.Tensor:
    """Replicate make_bhsd_prediction's per-channel min-max scaling to 0..255,
    then quantize with ceil so that ``bin > t`` matches the evaluator's strict
    ``map > threshold`` for every integer threshold t in 0..255."""
    channel_by_label = subtype_channel_indices(model_labels)
    maps = maps.detach().float()
    low = maps.amin(dim=(-2, -1), keepdim=True)
    high = maps.amax(dim=(-2, -1), keepdim=True)
    maps = (maps - low) / (high - low).clamp_min(1e-8) * 255.0
    return torch.ceil(maps).clamp_(0, 255).to(torch.int64), channel_by_label


def tune_mask_thresholds(extractor, loader: DataLoader, device: torch.device,
                         model_labels: tuple[str, ...], class_thresholds: dict[str, float],
                         mask_code_by_label: Mapping[str, int],
                         fallback: Mapping[str, float]) -> tuple[dict[str, float], dict[str, Any]]:
    """Select each subtype's mask threshold on the 0-255 grid by maximizing
    global pixel Dice over the BHSD tuning split (Algorithm 1, step 2).

    Pixels from slices whose class gate rejects the subtype contribute only
    ground-truth count (their prediction is empty), matching evaluation.
    """
    channel_by_label = subtype_channel_indices(model_labels)
    pos_hist = {label: np.zeros(256, dtype=np.int64) for label in SUBTYPES}
    neg_hist = {label: np.zeros(256, dtype=np.int64) for label in SUBTYPES}
    total_gt = {label: 0 for label in SUBTYPES}
    gate_rejected = {label: 0 for label in SUBTYPES}
    slice_count = 0

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        logits, maps = extractor(images)
        maps = resize_evidence_maps(maps, (images.shape[-2], images.shape[-1])).cpu()
        probabilities = torch.sigmoid(logits).cpu()
        bins, _ = scaled_map_bins(maps, model_labels)
        for index in range(images.shape[0]):
            slice_count += 1
            target = masks[index].numpy()
            probs = probabilities[index].flatten()
            for label in SUBTYPES:
                channel = channel_by_label[label]
                gt = (target == mask_code_by_label[label]).ravel()
                total_gt[label] += int(gt.sum())
                if float(probs[channel]) <= float(class_thresholds[label]):
                    gate_rejected[label] += int(gt.sum())
                    continue
                values = bins[index, channel].numpy().ravel()
                pos_hist[label] += np.bincount(values[gt], minlength=256)
                neg_hist[label] += np.bincount(values[~gt], minlength=256)

    tuned: dict[str, float] = {}
    report: dict[str, Any] = {"tuning_slices": slice_count}
    for label in SUBTYPES:
        if total_gt[label] == 0:
            tuned[label] = float(fallback[label])
            report[label] = {"status": "no_gt_in_tuning", "threshold": tuned[label]}
            continue
        cum_pos = np.cumsum(pos_hist[label][::-1])[::-1]  # pixels with bin > t
        cum_neg = np.cumsum(neg_hist[label][::-1])[::-1]
        thresholds = np.arange(256)
        tp = cum_pos.astype(np.float64)
        pred = (cum_pos + cum_neg).astype(np.float64)
        dice = 2.0 * tp / np.maximum(pred + total_gt[label], 1)
        best_t = int(np.argmax(dice))
        tuned[label] = float(best_t)
        report[label] = {
            "status": "tuned",
            "threshold": tuned[label],
            "dice_at_threshold": float(dice[best_t]),
            "gt_pixels": int(total_gt[label]),
            "gt_pixels_gate_rejected": int(gate_rejected[label]),
        }
    return tuned, report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bhsd-root", type=Path, required=True,
                        help="Prepared BHSD root containing images/ and labels/ subfolders")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="SegRDNet best_model.pth or checkpoint.pt")
    parser.add_argument("--calibration-data-dir", type=Path, required=True,
                        help="RSNA root used to select image-level thresholds")
    parser.add_argument("--calibration-metadata", type=Path, required=True,
                        help="RSNA CSV/parquet with image labels and a fixed split column")
    parser.add_argument("--calibration-image-dir", default="png_full")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--img-id-column", default="image_id")
    parser.add_argument("--img-name-column", default=None)
    parser.add_argument("--pooling", choices=("lse", "avg"), default="lse")
    parser.add_argument("--heatmap-source", choices=("fc3", "gradcam"), default="fc3",
                        help="fc3: forward-only pre-LSE evidence maps (Section 3.2's 128x128 class scores); "
                             "gradcam: Grad-CAM at lse3.check as Algorithm 1 literally writes it")
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--class-thresholds", default=None,
                        help="Optional explicit probabilities: epidural=...,intraparenchymal=...; "
                             "otherwise thresholds are selected by Youden J on RSNA validation")
    parser.add_argument("--label-columns", default=",".join(MODEL_LABELS),
                        help="Comma-separated output-channel order of the checkpoint, matching the "
                             "trainer's --label-columns (default: epidural,intraparenchymal,"
                             "intraventricular,subarachnoid,subdural,any)")
    parser.add_argument("--test-split-file", type=Path, default=None,
                        help="Official BHSD dataset.json or a CSV with a case-id column; restricts "
                             "evaluation to those cases (the release specifies 96 test and 96 train cases)")
    parser.add_argument("--test-split-name", default="test")
    parser.add_argument("--allow-unstable-thresholds", action="store_true",
                        help="Accept a calibration subtype with fewer than 10 positives instead of failing")
    parser.add_argument("--mask-thresholds", default=None,
                        help="Optional heatmap thresholds on [0,255] as label=value; defaults to "
                             "Chen & Kuo Table 4 thresholds for their Ours model")
    parser.add_argument(
        "--mask-code-map",
        default="official",
        help="Map subtype names to decoded BHSD mask IDs: 'official' follows dataset.json; "
             "'chen_upstream' uses the older loader's IVH/SDH-swapped mapping; or provide "
             "comma-separated label=id values.",
    )
    parser.add_argument(
        "--tune-mask-thresholds", action="store_true",
        help="Select mask thresholds on the 0-255 grid by maximizing Dice on the "
             "BHSD tuning split (--mask-tuning-split-file) instead of using the "
             "paper's Table 4 thresholds (Algorithm 1).",
    )
    parser.add_argument("--mask-tuning-split-file", type=Path, default=None,
                        help="CSV or dataset.json listing the BHSD tuning cases (e.g. splits/bhsd_tuning_scans.csv)")
    parser.add_argument("--mask-tuning-split-name", default="tuning")
    parser.add_argument("--image-subdir", default="images")
    parser.add_argument("--mask-subdir", default="labels")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output run directory (default: results/bhsd_dice/<timestamp>)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required; run this evaluation in a Kaggle GPU notebook.")
    for path, name in ((args.checkpoint, "checkpoint"), (args.bhsd_root, "BHSD root"),
                       (args.calibration_data_dir, "calibration data directory")):
        if not path.exists():
            raise SystemExit(f"{name} does not exist: {path}")
    model_labels = tuple(
        column.strip().lower() for column in args.label_columns.split(",") if column.strip()
    )
    try:
        subtype_channel_indices(model_labels)
    except ValueError as exc:
        raise SystemExit(
            f"--label-columns must be a permutation of {MODEL_LABELS}: {exc}"
        )

    calibration_metadata = args.calibration_metadata
    if not calibration_metadata.is_absolute():
        calibration_metadata = args.calibration_data_dir / calibration_metadata
    if not calibration_metadata.is_file():
        raise SystemExit(f"Calibration metadata not found: {calibration_metadata}")
    frame = read_table(calibration_metadata)
    required = set(MODEL_LABELS) | {args.split_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"Calibration metadata is missing columns: {missing}")
    val_rows = frame[frame[args.split_column].astype(str) == str(args.val_split)].copy()
    if val_rows.empty:
        raise SystemExit(
            f"No rows have {args.split_column}={args.val_split!r} in {calibration_metadata}"
        )
    for column in MODEL_LABELS:
        if val_rows[column].isna().any():
            raise SystemExit(f"Validation label column {column!r} contains missing values")
        values = set(pd.to_numeric(val_rows[column], errors="coerce").dropna().unique())
        if not values.issubset({0, 1}):
            raise SystemExit(f"Validation label column {column!r} is not binary: {sorted(values)}")

    rsna_image_dir = args.calibration_data_dir / args.calibration_image_dir
    if not rsna_image_dir.is_dir():
        raise SystemExit(f"RSNA calibration image directory not found: {rsna_image_dir}")
    available_indices = []
    missing_calibration_ids = []
    for index, row in val_rows.iterrows():
        try:
            resolve_image(rsna_image_dir, row, args.img_id_column, args.img_name_column)
            available_indices.append(index)
        except FileNotFoundError:
            missing_calibration_ids.append(str(row[args.img_name_column or args.img_id_column]))
    if missing_calibration_ids:
        print(
            f"WARNING: dropping {len(missing_calibration_ids)} RSNA validation rows "
            f"without images; calibration uses {len(available_indices)} available rows."
        )
    val_rows = val_rows.loc[available_indices].copy()
    if val_rows.empty:
        raise SystemExit("No RSNA validation images are available for threshold calibration")
    calibration_dataset = CalibrationDataset(
        val_rows, rsna_image_dir, args.img_id_column, MODEL_LABELS,
        args.img_name_column, args.img_size,
    )
    calibration_loader = DataLoader(
        calibration_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    image_root = args.bhsd_root / args.image_subdir
    mask_root = args.bhsd_root / args.mask_subdir
    if not image_root.is_dir() or not mask_root.is_dir():
        raise SystemExit(
            f"Expected paired BHSD folders: {image_root} and {mask_root}"
        )
    bhsd_dataset = BHSDDataset(image_root, mask_root, args.img_size)

    split_info: dict[str, Any] = {"enabled": False}
    if args.test_split_file:
        test_case_ids = load_split_case_ids(args.test_split_file, args.test_split_name)
        if all(len(Path(rel).parts) == 1 for _, _, rel in bhsd_dataset.pairs):
            raise SystemExit(
                "Test-split filtering needs per-case subfolders (images/<case_id>/...); "
                f"the prepared root {args.bhsd_root} has a flat layout"
            )
        pair_case_ids = {Path(rel).parts[0] for _, _, rel in bhsd_dataset.pairs}
        matched_cases = sorted(pair_case_ids & test_case_ids)
        if not matched_cases:
            raise SystemExit(
                f"None of the {len(pair_case_ids)} prepared cases match the "
                f"{len(test_case_ids)} {args.test_split_name!r} cases in {args.test_split_file}"
            )
        bhsd_dataset.pairs = [
            pair for pair in bhsd_dataset.pairs
            if Path(pair[2]).parts[0] in test_case_ids
        ]
        print(
            f"Official {args.test_split_name!r} split: {len(matched_cases)}/{len(test_case_ids)} "
            f"cases matched; evaluating {len(bhsd_dataset.pairs)} slices."
        )
        split_info = {
            "enabled": True,
            "file": str(args.test_split_file.resolve()),
            "split_name": args.test_split_name,
            "cases_in_split": len(test_case_ids),
            "cases_matched": len(matched_cases),
            "cases_missing_from_prepared": sorted(test_case_ids - pair_case_ids),
        }
    bhsd_loader = DataLoader(
        bhsd_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    class_thresholds = (
        parse_named_thresholds(args.class_thresholds, SUBTYPES, "--class-thresholds")
        if args.class_thresholds
        else None
    )
    mask_thresholds = (
        parse_named_thresholds(args.mask_thresholds, SUBTYPES, "--mask-thresholds")
        if args.mask_thresholds
        else dict(PAPER_MASK_THRESHOLDS)
    )
    if class_thresholds is not None and any(not 0.0 <= value <= 1.0 for value in class_thresholds.values()):
        raise SystemExit("Class thresholds must be probabilities in [0,1]")
    if any(not 0.0 <= value <= 255.0 for value in mask_thresholds.values()):
        raise SystemExit("Mask thresholds must be in [0,255]")
    mask_code_by_label = parse_mask_code_map(args.mask_code_map)

    device = torch.device("cuda")
    model = load_model(args.checkpoint, args.pooling, device)
    if args.heatmap_source == "gradcam":
        extractor = GradCAMMapExtractor(model, model_labels)
        print("Heatmap source: Grad-CAM at lse3.check (paper Algorithm 1 wording); "
              "one backward pass per subtype per batch - expect a slow run")
    else:
        extractor = FC3MapExtractor(model)
        print("Heatmap source: fc3 pre-LSE evidence maps (forward-only)")
    calibration_positive_counts: dict[str, int] = {}
    if class_thresholds is None:
        class_thresholds, calibration_positive_counts = calibrate_class_thresholds(
            extractor, calibration_loader, device, model_labels,
            args.allow_unstable_thresholds,
        )
    else:
        calibration_positive_counts = {
            label: int(pd.to_numeric(val_rows[label]).sum()) for label in SUBTYPES
        }

    mask_tuning_info: dict[str, Any] = {"enabled": False}
    if args.tune_mask_thresholds:
        if not args.mask_tuning_split_file:
            raise SystemExit("--tune-mask-thresholds requires --mask-tuning-split-file")
        tuning_case_ids = load_split_case_ids(args.mask_tuning_split_file, args.mask_tuning_split_name)
        tuning_dataset = BHSDDataset(image_root, mask_root, args.img_size)
        if all(len(Path(rel).parts) == 1 for _, _, rel in tuning_dataset.pairs):
            raise SystemExit(
                "Mask-threshold tuning needs per-case subfolders (images/<case_id>/...); "
                f"the prepared root {args.bhsd_root} has a flat layout"
            )
        pair_case_ids = {Path(rel).parts[0] for _, _, rel in tuning_dataset.pairs}
        matched_tuning = sorted(pair_case_ids & tuning_case_ids)
        if not matched_tuning:
            raise SystemExit(
                f"None of the {len(pair_case_ids)} prepared cases match the "
                f"{len(tuning_case_ids)} {args.mask_tuning_split_name!r} cases in "
                f"{args.mask_tuning_split_file}"
            )
        tuning_dataset.pairs = [
            pair for pair in tuning_dataset.pairs
            if Path(pair[2]).parts[0] in tuning_case_ids
        ]
        tuning_loader = DataLoader(
            tuning_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True,
        )
        tuned_thresholds, tuning_report = tune_mask_thresholds(
            extractor, tuning_loader, device, model_labels, class_thresholds,
            mask_code_by_label, PAPER_MASK_THRESHOLDS,
        )
        mask_thresholds = tuned_thresholds
        mask_tuning_info = {
            "enabled": True,
            "file": str(args.mask_tuning_split_file.resolve()),
            "split_name": args.mask_tuning_split_name,
            "cases_in_split": len(tuning_case_ids),
            "cases_matched": len(matched_tuning),
            "per_subtype": tuning_report,
        }
        print(f"Tuned mask thresholds on {len(matched_tuning)} tuning cases: {tuned_thresholds}")

    counts = empty_dice_counts()
    case_counts: dict[str, dict[str, dict[str, int]]] = {}
    slice_count = 0
    for images, masks, relative_paths in bhsd_loader:
        images = images.to(device, non_blocking=True)
        logits, maps = extractor(images)
        maps = resize_evidence_maps(maps, (args.img_size, args.img_size)).cpu()
        probabilities = torch.sigmoid(logits).cpu()
        for index, relative in enumerate(relative_paths):
            target = masks[index].numpy().astype(np.uint8, copy=False)
            prediction = make_bhsd_prediction(
                maps[index], probabilities[index], class_thresholds, mask_thresholds,
                mask_code_by_label, model_labels,
            )
            add_dice_counts(counts, prediction, target, mask_code_by_label)
            case_id = Path(relative).parts[0] if len(Path(relative).parts) > 1 else "case"
            case_counts.setdefault(case_id, empty_dice_counts())
            add_dice_counts(case_counts[case_id], prediction, target, mask_code_by_label)
            slice_count += 1

    dice_by_label, dice_average = dice_results(counts)
    case_dice_values = {label: [] for label in counts}
    for case_count in case_counts.values():
        case_dice, _ = dice_results(case_count)
        for label in counts:
            if case_dice[label] is not None:
                case_dice_values[label].append(case_dice[label])
    dice_by_case = {
        label: float(np.mean(values)) if values else None
        for label, values in case_dice_values.items()
    }
    case_defined = [value for value in dice_by_case.values() if value is not None]
    dice_by_case["average"] = float(np.mean(case_defined)) if case_defined else None
    report_dice = {
        REPORT_DICE_KEYS[label]: value
        for label, value in dice_by_label.items()
        if label in REPORT_DICE_KEYS
    }
    report_dice["average"] = dice_average
    run_dir = args.output or ROOT / "results" / "bhsd_dice" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = run_dir.resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty; choose a new folder: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "comparison_task": "chen_ich_validation_bhsd_test",
        "model": "SegRDNet",
        "checkpoint": str(args.checkpoint.resolve()),
        "pooling": args.pooling,
        "heatmap_source": extractor.source,
        "heatmap_target_layer": "lse3.check" if args.heatmap_source == "gradcam" else "fc3 output hook",
        "label_columns": list(model_labels),
        "bhsd_root": str(args.bhsd_root.resolve()),
        "official_test_split": split_info,
        "image_subdir": args.image_subdir,
        "mask_subdir": args.mask_subdir,
        "calibration_metadata": str(calibration_metadata.resolve()),
        "calibration_image_dir": str(rsna_image_dir.resolve()),
        "calibration_split": {"column": args.split_column, "value": args.val_split},
        "calibration_positive_counts": calibration_positive_counts,
        "calibration_rows_without_images": len(missing_calibration_ids),
        "class_thresholds_probability": class_thresholds,
        "class_threshold_source": (
            "user override" if args.class_thresholds
            else "Youden J on the RSNA validation split"
        ),
        "mask_thresholds_0_255": mask_thresholds,
        "mask_threshold_source": (
            "user override" if args.mask_thresholds
            else "0-255 grid on the BHSD tuning split" if mask_tuning_info["enabled"]
            else "Chen & Kuo Table 4, Ours row"
        ),
        "mask_threshold_tuning": mask_tuning_info,
        "mask_code_by_label": mask_code_by_label,
        "img_size": args.img_size,
        "dice_aggregation": "global pixel counts per class across all paired slices",
        "additional_aggregation": "mean per-case Dice, excluding case/class pairs empty in both prediction and target",
        "bhsd_cases_evaluated": len(case_counts),
        "bhsd_slices_evaluated": slice_count,
    }
    metrics = {
        "schema_version": 1,
        "model": "SegRDNet",
        "status": "completed",
        "exit_code": 0,
        "test": {
            "dataset": "BHSD",
            "slices": slice_count,
            "dice_per_subtype": report_dice,
            "dice_per_case_mean": dice_by_case,
            "dice_pixel_counts": counts,
            "dice_average": dice_average,
        },
        "notes": (
            "Dice is computed from thresholded subtype heatmaps. With "
            "heatmap_source=fc3 the maps are the pre-LSE per-class scores at "
            "fc3 (Section 3.2's 128x128 tensor, forward-only); with "
            "heatmap_source=gradcam they are Grad-CAM maps at lse3.check, as "
            "Algorithm 1 literally writes Grad-CAM(I). It is comparable to the "
            "paper only when model training, BHSD preprocessing, threshold "
            "calibration, and case selection match."
        ),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (run_dir / "test_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("case_id", "relative_slice", "image_path", "mask_path"))
        for image_path, mask_path, relative in bhsd_dataset.pairs:
            relative_path = Path(relative)
            case_id = relative_path.parts[0] if len(relative_path.parts) > 1 else "case"
            writer.writerow((case_id, relative, image_path.resolve(), mask_path.resolve()))
    lines = [
        "# BHSD Dice evaluation",
        "",
        f"- Checkpoint: `{config['checkpoint']}`",
        f"- Slices evaluated: {slice_count}",
        f"- Cases evaluated: {len(case_counts)}",
        (
            f"- Case selection: official {args.test_split_name!r} split from "
            f"`{args.test_split_file}` ({split_info['cases_matched']} of "
            f"{split_info['cases_in_split']} cases matched)"
            if split_info["enabled"] else "- Case selection: all prepared cases (no split file supplied)"
        ),
        f"- Dice aggregation: {config['dice_aggregation']}",
        f"- Class thresholds: {config['class_threshold_source']}.",
        f"- Mask thresholds: {config['mask_threshold_source']}.",
        (
            "- Mask-threshold tuning: {:d}/{:d} '{}' cases matched from `{}`.".format(
                mask_tuning_info["cases_matched"], mask_tuning_info["cases_in_split"],
                mask_tuning_info["split_name"], mask_tuning_info["file"],
            ) if mask_tuning_info["enabled"] else ""
        ),
        "",
        "| Class | Dice | Ground-truth pixels | Predicted pixels |",
        "|---|---:|---:|---:|",
    ]
    for label in ("normal", "intraparenchymal", "intraventricular", "subarachnoid", "subdural", "epidural"):
        value = dice_by_label[label]
        dice_text = f"{value:.6f}" if value is not None else "undefined"
        lines.append(
            f"| {label} | {dice_text} | {counts[label]['ground_truth']} | {counts[label]['predicted']} |"
        )
    avg_text = f"{dice_average:.6f}" if dice_average is not None else "undefined"
    lines.extend([f"| **Average** | **{avg_text}** |  |  |", ""])
    (run_dir / "evaluation_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Evaluated {slice_count} BHSD slices.")
    print(f"Dice summary: {run_dir / 'evaluation_summary.md'}")
    print(f"Metrics: {run_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

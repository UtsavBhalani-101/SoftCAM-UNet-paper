"""Sanity tests for the Algorithm-1 evaluation path (Day-0 gate).

No model or dataset needed: builds synthetic evidence maps and masks and
pushes them through make_bhsd_prediction + the Dice counters.

Gate 1: ground truth as the prediction (perfect evidence maps, perfect class
        probabilities, zero thresholds) gives Dice near 1.0 for every class.
Gate 2: random heatmaps with random class probabilities give Dice near 0.

Usage:
  python scripts/sanity_test_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.bhsd_dice import (
    BHSD_CODE_BY_LABEL,
    MODEL_LABELS,
    SUBTYPES,
    add_dice_counts,
    dice_results,
    empty_dice_counts,
    make_bhsd_prediction,
    subtype_channel_indices,
)

SIZE = 512
RNG = np.random.default_rng(42)


def build_ground_truth() -> np.ndarray:
    """One 512x512 BHSD-coded mask with three disjoint lesions + normal."""
    gt = np.zeros((SIZE, SIZE), dtype=np.uint8)
    gt[60:100, 60:100] = BHSD_CODE_BY_LABEL["intraparenchymal"]
    gt[200:230, 250:290] = BHSD_CODE_BY_LABEL["subarachnoid"]
    gt[380:420, 400:440] = BHSD_CODE_BY_LABEL["epidural"]
    return gt


def maps_for(gt: np.ndarray, model_labels: tuple[str, ...], perfect: bool) -> torch.Tensor:
    """(6,H,W) evidence maps: 255 on the class's GT pixels, 0 elsewhere when
    perfect; uniform random in [0,1] otherwise."""
    channel = subtype_channel_indices(model_labels)
    maps = torch.zeros((len(model_labels), SIZE, SIZE))
    if perfect:
        for label in SUBTYPES:
            maps[channel[label]] = torch.from_numpy(
                (gt == BHSD_CODE_BY_LABEL[label]).astype(np.float32) * 255.0
            )
    else:
        maps = torch.from_numpy(RNG.random((len(model_labels), SIZE, SIZE)).astype(np.float32))
    return maps


def probs_for(gt: np.ndarray, model_labels: tuple[str, ...], perfect: bool) -> torch.Tensor:
    channel = subtype_channel_indices(model_labels)
    if perfect:
        p = torch.zeros(len(model_labels))
        for label in SUBTYPES:
            p[channel[label]] = 1.0 if (gt == BHSD_CODE_BY_LABEL[label]).any() else 0.0
        return p
    return torch.from_numpy(RNG.random(len(model_labels)).astype(np.float32))


def run_case(gt: np.ndarray, perfect: bool, trials: int = 5) -> dict[str, float | None]:
    counts = empty_dice_counts()
    for _ in range(trials):
        maps = maps_for(gt, MODEL_LABELS, perfect)
        probs = probs_for(gt, MODEL_LABELS, perfect)
        class_thresholds = {label: 0.0 if perfect else 0.5 for label in SUBTYPES}
        mask_thresholds = {label: 0.0 if perfect else 127.0 for label in SUBTYPES}
        prediction = make_bhsd_prediction(
            maps, probs, class_thresholds, mask_thresholds, BHSD_CODE_BY_LABEL, MODEL_LABELS,
        )
        add_dice_counts(counts, prediction, gt, BHSD_CODE_BY_LABEL)
    dice, average = dice_results(counts)
    return {**dice, "_average": average}


def main() -> int:
    gt = build_ground_truth()

    perfect = run_case(gt, perfect=True, trials=1)
    print("Gate 1 (GT as prediction):")
    for label in ("normal", *SUBTYPES):
        value = perfect[label]
        print(f"  {label:>20s}: {value:.6f}" if value is not None else f"  {label:>20s}: undefined")
    avg = perfect["_average"]
    defined = [perfect[label] for label in ("normal", *SUBTYPES) if perfect[label] is not None]
    print(f"  {'average':>20s}: {avg:.6f}")
    gate1 = avg is not None and avg > 0.999 and defined and all(v > 0.999 for v in defined)
    print("  PASS (Dice ~ 1.0)" if gate1 else "  FAIL")

    randoms = run_case(gt, perfect=False, trials=20)
    print("Gate 2 (random heatmaps, 20 trials pooled):")
    for label in ("normal", *SUBTYPES):
        value = randoms[label]
        print(f"  {label:>20s}: {value:.6f}" if value is not None else f"  {label:>20s}: undefined")
    avg = randoms["_average"]
    print(f"  {'average':>20s}: {avg:.6f}")
    gate2 = avg is not None and avg < 0.1
    print("  PASS (Dice ~ 0)" if gate2 else "  FAIL")

    if gate1 and gate2:
        print("Sanity gate: PASS")
        return 0
    print("Sanity gate: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

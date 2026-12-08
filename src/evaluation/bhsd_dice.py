"""Helpers for Chen & Kuo-style BHSD multiclass Dice evaluation."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
import torch.nn.functional as F


# Order of the RSNA trainer's six output channels. The trainer builds its
# target tensor from --label-columns in that order (launcher default:
# epidural,intraparenchymal,intraventricular,subarachnoid,subdural,any), so the
# "any" channel is LAST. Every channel index below is derived from this tuple;
# do not assume any fixed position for a label.
MODEL_LABELS = (
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
)
SUBTYPES = tuple(label for label in MODEL_LABELS if label != "any")
ANY_LABEL = "any"


def subtype_channel_indices(model_labels: tuple[str, ...]) -> dict[str, int]:
    """Map each subtype label to its output-channel index in ``model_labels``."""
    if set(model_labels) != set(MODEL_LABELS) or len(model_labels) != len(MODEL_LABELS):
        raise ValueError(
            f"model_labels must be a permutation of {MODEL_LABELS}; got {model_labels}"
        )
    return {label: index for index, label in enumerate(model_labels) if label != ANY_LABEL}

# Values after the upstream BHSD loader divides its 8-bit mask values by 51.
# The BHSD release's subtype IDs are not in the model output order.
# Official BHSD dataset.json integer IDs. They are configurable at evaluation
# time because Chen & Kuo's older loader swaps the IVH and SDH codes.
BHSD_CODE_BY_LABEL = {
    "normal": 0,
    "epidural": 1,
    "intraparenchymal": 2,
    "intraventricular": 3,
    "subarachnoid": 4,
    "subdural": 5,
}
CHEN_UPSTREAM_CODE_BY_LABEL = {
    "normal": 0,
    "epidural": 1,
    "intraparenchymal": 2,
    "subdural": 3,
    "subarachnoid": 4,
    "intraventricular": 5,
}

# Chen & Kuo's Table 4 mask thresholds for their "Ours" model, keyed by
# subtype label. Apply them to the subtype channel found via
# subtype_channel_indices(model_labels), not to a fixed channel position.
PAPER_MASK_THRESHOLDS = {
    "epidural": 25.0,
    "intraparenchymal": 75.0,
    "intraventricular": 125.0,
    "subarachnoid": 125.0,
    "subdural": 75.0,
}


def decode_bhsd_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a BHSD PNG mask to integer class IDs 0..5.

    The upstream data loader expects 8-bit labels encoded in multiples of 51
    and converts them to IDs by rounding ``value / 51``. Already-decoded IDs
    are accepted too. Other encodings fail loudly to prevent silent label
    corruption.
    """
    values = np.asarray(mask)
    if values.ndim == 3:
        if not np.all(values == values[..., :1]):
            raise ValueError("BHSD label PNG must be single-channel or grayscale RGB")
        values = values[..., 0]
    values = values.astype(np.int64, copy=False)
    unique = np.unique(values)
    if np.all((unique >= 0) & (unique <= 5)):
        decoded = values
    elif np.all((unique >= 0) & (unique <= 255)) and np.all(unique % 51 == 0):
        decoded = np.rint(values / 51.0).astype(np.int64)
    else:
        raise ValueError(
            "Unsupported BHSD mask values. Expected class IDs 0..5 or "
            "8-bit labels encoded as multiples of 51; got "
            f"{unique[:16].tolist()}"
        )
    if np.any((decoded < 0) | (decoded > 5)):
        raise ValueError("Decoded BHSD mask contains a class ID outside 0..5")
    return decoded


def resize_evidence_maps(maps: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Upsample class evidence maps to mask resolution using bilinear resize."""
    return F.interpolate(maps, size=size, mode="bilinear", align_corners=False)


def make_bhsd_prediction(
    evidence_maps: torch.Tensor,
    class_probabilities: torch.Tensor,
    class_thresholds: Mapping[str, float],
    mask_thresholds: Mapping[str, float] = PAPER_MASK_THRESHOLDS,
    mask_code_by_label: Mapping[str, int] = BHSD_CODE_BY_LABEL,
    model_labels: tuple[str, ...] = MODEL_LABELS,
) -> np.ndarray:
    """Build one BHSD-coded predicted mask from one sample's fc3 maps.

    ``evidence_maps`` is (6,H,W) whose channels follow ``model_labels`` order.
    Each subtype map is min-max scaled independently to [0,255], then gated by
    its calibrated image-level class threshold (read from the subtype's own
    output channel) and subtype mask threshold. The winning surviving subtype
    is assigned to each pixel; pixels with no surviving subtype remain
    normal/background (0).
    """
    if evidence_maps.ndim != 3 or evidence_maps.shape[0] != len(model_labels):
        raise ValueError(
            f"Expected evidence maps shaped ({len(model_labels)},H,W), got {tuple(evidence_maps.shape)}"
        )
    if class_probabilities.numel() != len(model_labels):
        raise ValueError(
            f"Expected {len(model_labels)} pooled class probabilities in model label order"
        )
    channel_by_label = subtype_channel_indices(model_labels)

    maps = evidence_maps.detach().float()
    low = maps.amin(dim=(-2, -1), keepdim=True)
    high = maps.amax(dim=(-2, -1), keepdim=True)
    maps = (maps - low) / (high - low).clamp_min(1e-8) * 255.0

    # -inf ensures pixels rejected by all thresholds become normal rather
    # than spuriously selecting the first subtype through argmax tie-breaking.
    candidates = torch.full(
        (len(SUBTYPES), maps.shape[-2], maps.shape[-1]), float("-inf")
    )
    probs = class_probabilities.detach().float().flatten()
    for candidate_index, label in enumerate(SUBTYPES):
        if label not in class_thresholds:
            raise ValueError(f"Missing class threshold for {label}")
        if label not in mask_thresholds:
            raise ValueError(f"Missing mask threshold for {label}")
        if float(probs[channel_by_label[label]]) <= float(class_thresholds[label]):
            continue
        class_map = maps[channel_by_label[label]]
        keep = class_map > float(mask_thresholds[label])
        candidates[candidate_index] = torch.where(
            keep, class_map, torch.full_like(class_map, float("-inf"))
        )

    best_score, best_candidate = candidates.max(dim=0)
    prediction = torch.zeros_like(best_candidate, dtype=torch.uint8)
    has_prediction = torch.isfinite(best_score)
    # Candidate channels are exactly SUBTYPES; translate them to BHSD IDs.
    for candidate_index, label in enumerate(SUBTYPES):
        prediction[has_prediction & (best_candidate == candidate_index)] = mask_code_by_label[label]
    return prediction.cpu().numpy()


def empty_dice_counts() -> dict[str, dict[str, int]]:
    labels = ("normal", "intraparenchymal", "intraventricular", "subarachnoid", "subdural", "epidural")
    return {label: {"intersection": 0, "predicted": 0, "ground_truth": 0} for label in labels}


def add_dice_counts(counts: dict[str, dict[str, int]], prediction: np.ndarray,
                    ground_truth: np.ndarray,
                    mask_code_by_label: Mapping[str, int] = BHSD_CODE_BY_LABEL) -> None:
    """Accumulate pixel counts for global Dice over a set of slices."""
    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Prediction/mask shape mismatch: {prediction.shape} vs {ground_truth.shape}"
        )
    for label, class_id in mask_code_by_label.items():
        pred = prediction == class_id
        target = ground_truth == class_id
        counts[label]["intersection"] += int(np.logical_and(pred, target).sum())
        counts[label]["predicted"] += int(pred.sum())
        counts[label]["ground_truth"] += int(target.sum())


def dice_results(counts: Mapping[str, Mapping[str, int]]) -> tuple[dict[str, float | None], float | None]:
    """Return global pixel Dice per class and the mean of defined classes."""
    result: dict[str, float | None] = {}
    for label, values in counts.items():
        denominator = int(values["predicted"]) + int(values["ground_truth"])
        result[label] = (
            2.0 * int(values["intersection"]) / denominator
            if denominator
            else None
        )
    defined = [value for value in result.values() if value is not None]
    average = float(np.mean(defined)) if defined else None
    result["average"] = average
    return result, average

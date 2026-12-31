"""Generate interpretability heatmaps for a trained B-cos BagNet-33 run.

By default save signed patch and native B-cos pixel maps for the predicted
grade, plus positive-only localization scores. --method patch skips attribution.
Raw .npz maps each sum to the target logit minus the bias.

Step 1 - heatmap from the model alone (no DDR labels involved):
  1. Preprocess the image exactly like APTOS training: resize to the run's
     img_size, no crop, and build the 6-channel RGB + inverted-RGB input with
     NO mean/std normalization (B-cos convention).
  2. Forward pass; the 1x1 B-cos classifier conv (model.fc) yields one
     spatial class map per grade (~60x60 at 512 px input) before the
     global average pool.
  3. Pick ONE channel by a fixed rule (--channel-rule, default: the predicted
     grade's map), keep only its positive part, upsample to image size.

Step 2 - score against DDR lesion masks (DDR is only a scoring set; nothing
  trains on it): masks are merged into one binary any-lesion mask, kept at
  the original resolution (nearest-neighbour resize when needed), and the
  heatmap is scored with pixel precision, sensitivity, top-k patch precision,
  and Dice, averaged over images and broken down by predicted grade.

Figures follow generate_softcam_ddr_heatmaps.py: overlays of the heatmap on
the image with the mask outline, stratified --per-grade images per predicted
grade (default 20, matching softcam_ddr_heatmaps_20_per_grade). Every scored
image is also listed in heatmap_index.csv, so figures and scores stay
separable.

Optional extras:
  --deletion-steps N: deletion curve (no mask needed): occlude the top-ranked
     patches of the heatmap in N increments and record the predicted-class
     confidence fall. Applied to the figure-selected images.
  --ddr-qwk: report the model's QWK on the DDR grading subset before any
     localization number is read (requires the DDR grading CSV in the mount).

The run directory (--run-dir) is expected to hold best_model.pth and
config.yaml as written by scripts/run_bcos_bagnet_aptos.py; it can be a
read-only mounted Kaggle dataset, in which case pass --out-dir under
/kaggle/working.

Example (Kaggle):
  python scripts/generate_bcos_bagnet_ddr_heatmaps.py \
    --run-dir /kaggle/input/<run-dataset>/<run-folder> \
    --ddr-root /kaggle/input/datasets/antiti/ddr-dataset-full \
    --out-dir /kaggle/working/bcos_bagnet_ddr_heatmaps \
    --per-grade 20 --ddr-qwk
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

EVIDENCE_THRESHOLD = 0.5
# A patch counts as lesion-positive if at least this fraction of its pixels
# is covered by the ground-truth mask.
PATCH_POSITIVE_FRACTION = 0.1
# Occlusion fill for the deletion curve: 0.5 gray is self-consistent in the
# 6-channel input (inverted channel = 1 - rgb also gives 0.5).
OCCLUSION_FILL = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["both", "patch"], default="both",
                        help="Compare signed patch and pixel evidence, or run legacy patch scoring.")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="Run directory from run_bcos_bagnet_aptos.py "
                             "(contains best_model.pth + config.yaml). "
                             "Auto-detected under /kaggle/input if omitted.")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Explicit checkpoint path; defaults to "
                             "<run-dir>/best_model.pth.")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Where to write heatmaps. Defaults to "
                             "/kaggle/working/bcos_bagnet_ddr_heatmaps when it "
                             "exists, else <run-dir>/heatmaps; pass a writable "
                             "path when the run dir is a read-only mount.")
    parser.add_argument("--ddr-root", type=Path, default=None,
                        help="DDR root with lesion_segmentation/; auto-detected if omitted.")
    parser.add_argument("--channel-rule", choices=["predicted", "true_grade", "sum_positive"],
                        default="predicted",
                        help="Which grade channel becomes the heatmap. Use the SAME rule "
                             "for every model in the paper. predicted: the predicted "
                             "grade's map (simplest). true_grade: the true grade's map "
                             "where a label exists. sum_positive: softmax-weighted sum of "
                             "positive-grade evidence.")
    parser.add_argument("--per-grade", type=int, default=20,
                        help="DDR overlay figures per predicted grade "
                             "(0 disables figure generation).")
    parser.add_argument("--img-size", type=int, default=None,
                        help="Model input size; defaults to the run config's img_size.")
    parser.add_argument("--deletion-steps", type=int, default=10,
                        help="Deletion-curve increments for the figure-selected "
                             "images; 0 disables the deletion test.")
    parser.add_argument("--ddr-qwk", action="store_true",
                        help="Also compute QWK on the DDR grading subset.")
    parser.add_argument("--score-all-ddr", action="store_true",
                        help="Score every annotated DDR image (default: also every "
                             "annotated image; figures stay limited to --per-grade).")
    parser.add_argument("--smooth-sigma", type=float, default=0.0,
                        help="Gaussian sigma (pixels) applied to the upsampled heatmap "
                             "before fundus masking; purely cosmetic, scoring uses the "
                             "same processed map. 0 disables.")
    parser.add_argument("--strip-max-side", type=int, default=512,
                        help="Max panel side (pixels) for the SoftCAM-style strip figures.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="torch device; defaults to cuda if available.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Run discovery and model loading
# ---------------------------------------------------------------------------

def find_run_dir(override: Path | None) -> Path:
    if override is not None:
        assert override.is_dir(), f"Run directory not found: {override}"
        return override

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        candidates = []
        for pattern in ("*/best_model.pth", "*/*/best_model.pth", "*/*/*/best_model.pth"):
            candidates.extend(p.parent for p in kaggle_input.glob(pattern))
        candidates = sorted(set(candidates))
        usable = [p for p in candidates if (p / "best_model.pth").is_file()]
        if len(usable) == 1:
            return usable[0]
        if usable:
            raise SystemExit(
                f"Multiple run directories contain best_model.pth: "
                f"{[str(p) for p in usable]}. Pass --run-dir explicitly."
            )
    raise SystemExit(
        "No run directory found. Pass --run-dir pointing at the folder that "
        "holds best_model.pth and config.yaml from run_bcos_bagnet_aptos.py."
    )


def load_run_config(run_dir: Path) -> dict:
    for name in ("config.yaml", "config.json"):
        path = run_dir / name
        if path.is_file():
            try:
                return yaml.safe_load(path.read_text()) or {}
            except (OSError, yaml.YAMLError):
                pass
    return {}


def config_int(config: dict, key: str) -> int | None:
    value = config.get(key)
    if value is None:
        return None
    match = re.search(r"-?\d+", str(value))
    return int(match.group()) if match else None


def load_model(run_dir: Path, checkpoint_path: Path, device):
    from src.models import bcos_bagnet33

    model = bcos_bagnet33(num_classes=5, in_chans=6)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, checkpoint_path


def bcos_transform(image: Image.Image, img_size: int) -> torch.Tensor:
    """APTOS preprocessing for the B-cos model: resize, no crop, 6-channel
    RGB + inverted RGB, NO normalization."""
    tensor = transforms.functional.resize(image, (img_size, img_size))
    tensor = transforms.functional.to_tensor(tensor)
    return torch.cat([tensor, 1.0 - tensor], dim=0)


# ---------------------------------------------------------------------------
# Evidence map (Step 1: model only)
# ---------------------------------------------------------------------------

def channel_evidence(class_maps, logits, rule, true_label=None):
    """Pick ONE grade channel by the fixed rule, at the native patch grid.

    class_maps: (5, gh, gw) numpy, logits: (5,) numpy.
    Returns (positive evidence grid gh x gw, predicted grade).
    """
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    prediction = int(np.argmax(logits))
    if rule == "predicted":
        channel = class_maps[prediction]
    elif rule == "true_grade":
        assert true_label is not None, "true_grade rule needs a label"
        channel = class_maps[int(true_label)]
    elif rule == "sum_positive":
        weights = probs[1:]
        channel = (np.maximum(class_maps[1:], 0.0) * weights[:, None, None]).sum(axis=0)
    else:
        raise ValueError(f"Unknown channel rule: {rule}")
    return np.maximum(channel, 0.0), prediction


def upsample_normalize(evidence_grid, out_size):
    """Positive part -> bilinear upsample to out_size -> per-image max normalize."""
    tensor = torch.from_numpy(evidence_grid).float()[None, None]
    up = F.interpolate(tensor, size=out_size, mode="bilinear", align_corners=False)[0, 0].numpy()
    peak = float(up.max()) if up.size else 0.0
    if peak > 0:
        up = up / peak
    return up


# ---------------------------------------------------------------------------
# Metrics (Step 2: score against DDR masks)
# ---------------------------------------------------------------------------

def pixel_metrics(prediction_mask, target_mask):
    tp = int(np.logical_and(prediction_mask, target_mask).sum())
    pred_pos = int(prediction_mask.sum())
    gt_pos = int(target_mask.sum())
    precision = tp / pred_pos if pred_pos else None
    sensitivity = tp / gt_pos if gt_pos else None
    dice = (2.0 * tp / (pred_pos + gt_pos)) if (pred_pos + gt_pos) else None
    return precision, sensitivity, dice


def topk_patch_precision(evidence_grid, target_mask):
    """k = number of lesion-positive patches (>= PATCH_POSITIVE_FRACTION coverage);
    precision = fraction of the top-k evidence patches that are lesion-positive."""
    gh, gw = evidence_grid.shape
    height, width = target_mask.shape
    target = torch.from_numpy(target_mask.astype(np.float32))[None, None]
    grid = F.adaptive_avg_pool2d(target, output_size=(gh, gw))[0, 0].numpy()
    gt_positive = grid >= PATCH_POSITIVE_FRACTION
    k = int(gt_positive.sum())
    if k == 0:
        return None, 0
    patch_scores = evidence_grid.reshape(-1)
    topk = np.argsort(patch_scores)[::-1][:k]
    hits = int(gt_positive.reshape(-1)[topk].sum())
    return hits / k, k


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def fundus_mask(image_rgb, brightness_threshold=12):
    """Binary mask of the retinal circle: threshold brightness, keep the largest
    component, close small holes. Evidence outside it is an artifact of the
    black surround and image borders, not lesion evidence."""
    import cv2

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, brightness_threshold, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(binary.shape, np.uint8)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest], -1, 255, -1)
    return mask > 0


def postprocess_evidence(evidence, image_rgb, smooth_sigma=0.0):
    """Optional Gaussian smoothing, then restrict to the fundus region."""
    if smooth_sigma > 0:
        import cv2

        evidence = cv2.GaussianBlur(evidence, (0, 0), smooth_sigma)
        peak = float(evidence.max())
        if peak > 0:
            evidence = evidence / peak
    evidence = evidence * fundus_mask(image_rgb)
    peak = float(evidence.max())
    if peak > 0:
        evidence = evidence / peak
    return evidence.astype(np.float32)


def resize_panel(image, max_side):
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image
    import cv2

    return cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def add_title(image, title):
    import cv2

    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 34), (0, 0, 0), thickness=-1)
    cv2.putText(result, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def save_strip(image_rgb, evidence, gt_mask, out_path, prediction,
               dataset="DDR", max_side=512):
    """Same three-panel strip format as generate_softcam_ddr_heatmaps.py:
    fundus image | JET evidence overlay (+ lesion outline) | union mask."""
    import cv2

    heatmap_u8 = np.clip(evidence * 255, 0, 255).astype(np.uint8)
    color_map = cv2.cvtColor(cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET),
                             cv2.COLOR_BGR2RGB)
    if color_map.shape[:2] != image_rgb.shape[:2]:
        color_map = cv2.resize(color_map, (image_rgb.shape[1], image_rgb.shape[0]))
    blended = cv2.addWeighted(image_rgb, 0.58, color_map, 0.42, 0)

    outline_title = "positive evidence"
    if gt_mask is not None:
        contours, _ = cv2.findContours(
            gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(blended, contours, -1, (0, 255, 0), thickness=2)
        outline_title += " + lesion outline"

    panels = [
        add_title(resize_panel(image_rgb, max_side), f"{dataset} fundus image"),
        add_title(resize_panel(blended, max_side),
                  f"Predicted grade {prediction}: {outline_title}"),
    ]
    if gt_mask is not None:
        mask_panel = np.where(gt_mask[..., None],
                              np.array([255, 255, 255], dtype=np.uint8), 0)
        panels.append(add_title(resize_panel(mask_panel, max_side),
                                f"{dataset} union lesion mask"))
    panel_height = min(panel.shape[0] for panel in panels)
    panels = [
        cv2.resize(panel, (panel.shape[1], panel_height), interpolation=cv2.INTER_AREA)
        for panel in panels
    ]
    Image.fromarray(np.concatenate(panels, axis=1)).save(out_path)


def save_overlay(evidence, image_rgb, out_path):
    import cv2

    heatmap = cv2.applyColorMap(np.uint8(255 * np.clip(evidence, 0, 1)), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    if heatmap.shape[:2] != image_rgb.shape[:2]:
        heatmap = cv2.resize(heatmap, (image_rgb.shape[1], image_rgb.shape[0]))
    overlay = cv2.addWeighted(image_rgb, 0.6, heatmap, 0.4, 0)
    Image.fromarray(overlay).save(out_path)


def save_panel(image_rgb, evidence, grade_maps, gt_mask, out_path, image_id, gt_label, prediction):
    cols = 2 + (grade_maps.shape[0] - 1)  # original, evidence, grades 1..4
    fig, axes = plt.subplots(2, cols, figsize=(3 * cols, 6))
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title("original")
    axes[1, 0].axis("off")

    axes[0, 1].imshow(image_rgb)
    axes[0, 1].imshow(evidence, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    axes[0, 1].set_title("heatmap (positive part)")
    axes[1, 1].imshow(evidence, cmap="jet", vmin=0, vmax=1)
    axes[1, 1].set_title("heatmap")

    for offset, grade in enumerate(range(1, grade_maps.shape[0]), start=2):
        grade_map = grade_maps[grade]
        span = max(abs(float(grade_map.min())), abs(float(grade_map.max())), 1e-8)
        for row in range(2):
            ax = axes[row, offset]
            ax.imshow(image_rgb if row == 0 else grade_map,
                      cmap=None if row == 0 else "RdBu_r",
                      vmin=-span if row == 1 else None,
                      vmax=span if row == 1 else None)
            if row == 0:
                ax.imshow(grade_map, cmap="RdBu_r", alpha=0.5, vmin=-span, vmax=span)
            ax.set_title(f"grade {grade} map" + (" overlay" if row == 0 else ""))

    if gt_mask is not None:
        for ax in (axes[0, 1], axes[1, 1]):
            ax.contour(gt_mask.astype(float), levels=[0.5], colors="lime", linewidths=1.5)

    fig.suptitle(f"{image_id}  gt={gt_label}  pred={prediction}", fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def load_union_mask(mask_paths, original_size):
    """Merge DDR lesion types into one binary mask at the ORIGINAL resolution;
    nearest-neighbour resize so masks stay aligned with the image."""
    height, width = original_size
    union = np.zeros((height, width), dtype=bool)
    for mask_path in mask_paths:
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L")) > 0
        if mask.shape != (height, width):
            mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
            mask = np.asarray(
                mask_image.resize((width, height), Image.Resampling.NEAREST)
            ) > 0
        union |= mask
    return union


def deletion_curve(model, x, evidence_grid, steps, original_prob, grade):
    """Occlude patches in descending evidence order with gray (0.5 in both the
    RGB and inverted channels); record predicted-class confidence."""
    gh, gw = evidence_grid.shape
    _, _, height, width = x.shape
    y = np.linspace(0, height, gh + 1, dtype=int)
    x_edges = np.linspace(0, width, gw + 1, dtype=int)
    order = np.argsort(evidence_grid.reshape(-1))[::-1]
    total = gh * gw
    probs = [original_prob]
    for i in range(1, steps + 1):
        count = int(round(i * total / steps))
        x_occluded = x.clone()
        for flat in order[:count]:
            r, c = divmod(int(flat), gw)
            x_occluded[:, :, y[r]:y[r+1], x_edges[c]:x_edges[c+1]] = OCCLUSION_FILL
        with torch.inference_mode():
            logits = model(x_occluded)
            prob = torch.softmax(logits, dim=1)[0, grade].item()
        probs.append(prob)
    # Area above the confidence curve, normalized to [0, 1]: higher = evidence
    # regions genuinely drive the prediction.
    xs = np.linspace(0.0, 1.0, steps + 1)
    auc = float(1.0 - np.trapezoid(probs, xs))
    return probs, auc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    from _bcos_maps import contributions, save_comparison

    args = parse_args()
    if args.method == "both" and args.channel_rule != "predicted":
        raise SystemExit("Use --channel-rule predicted for paired maps, or --method patch for other rules.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    run_dir = find_run_dir(args.run_dir)
    checkpoint_path = args.checkpoint or (run_dir / "best_model.pth")
    assert checkpoint_path.is_file(), f"Checkpoint not found: {checkpoint_path}"
    config = load_run_config(run_dir)
    img_size = args.img_size or config_int(config, "img_size") or 512

    if args.out_dir is not None:
        heatmap_root = args.out_dir.resolve()
    elif Path("/kaggle/working").is_dir():
        heatmap_root = Path("/kaggle/working/bcos_bagnet_ddr_heatmaps")
    else:
        heatmap_root = run_dir / "heatmaps"
    heatmap_root.mkdir(parents=True, exist_ok=True)

    print(f"Run directory: {run_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Input size: {img_size}")
    print(f"Heatmaps output: {heatmap_root}")
    print(f"Channel rule: {args.channel_rule} (use the same rule for every model)")

    model, checkpoint_path = load_model(run_dir, checkpoint_path, device)

    ddr_root = args.ddr_root
    if ddr_root is None:
        kaggle_input = Path("/kaggle/input")
        roots = [
            p for p in kaggle_input.rglob("lesion_segmentation")
            if p.is_dir()
        ] if kaggle_input.is_dir() else []
        assert roots, "DDR root with lesion_segmentation/ not found; pass --ddr-root."
        ddr_root = roots[0].parent
    ddr_root = ddr_root.resolve()
    assert (ddr_root / "lesion_segmentation").is_dir(), (
        f"DDR root must contain lesion_segmentation/: {ddr_root}"
    )

    from check_ddr_kaggle import check_grading, collect_masks, discover, find_image_for

    ddr_dir = heatmap_root / "ddr"
    ddr_dir.mkdir(exist_ok=True)
    layout = discover(str(ddr_root))
    masks_by_type = collect_masks(layout["mask_dirs"])
    image_ids = set()
    for per_image in masks_by_type.values():
        image_ids.update(per_image)
    ordered = sorted(image_ids)
    print(f"DDR root: {ddr_root}")
    print(f"DDR annotated images: {len(ordered)}; masks used for scoring only, "
          "nothing trains on DDR.")

    class_maps_capture = {}

    def capture_class_maps(_module, _inputs, output):
        class_maps_capture["maps"] = output.detach()

    hook = model.fc.register_forward_hook(capture_class_maps)

    def forward_image(image: Image.Image):
        x = bcos_transform(image, img_size).unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(x)
            class_maps = class_maps_capture.pop("maps")[0].float().cpu().numpy()
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        return x, class_maps, logits[0].float().cpu().numpy(), probs

    try:
        # --- Pass 1: predicted grade for every annotated image ---------------
        predictions = {}
        for index, image_id in enumerate(ordered, start=1):
            image_path = find_image_for(image_id, layout["image_dirs"])
            if image_path is None:
                continue
            with Image.open(image_path) as source:
                _, _, logits_np, _ = forward_image(source.convert("RGB"))
            predictions[image_id] = int(np.argmax(logits_np))
            if index % 100 == 0 or index == len(ordered):
                print(f"Grade-selection inference: {index}/{len(ordered)}")
        by_grade = defaultdict(list)
        for image_id in ordered:
            if image_id in predictions:
                by_grade[predictions[image_id]].append(image_id)
        print("Annotated images by predicted grade:",
              {grade: len(ids) for grade, ids in sorted(by_grade.items())})

        # --- Figure selection: --per-grade images per predicted grade --------
        rng = random.Random(args.seed)
        figure_ids = set()
        if args.per_grade > 0:
            for grade in range(5):
                ids = list(by_grade.get(grade, []))
                rng.shuffle(ids)
                figure_ids.update(ids[: args.per_grade])
            print("Figure selection per predicted grade:",
                  {grade: sum(1 for i in figure_ids if predictions.get(i) == grade)
                   for grade in range(5)})

        # --- Pass 2: score every annotated image ------------------------------
        rows = []
        deletion_curves = {}
        native_curves = {}
        for index, image_id in enumerate(ordered, start=1):
            image_path = find_image_for(image_id, layout["image_dirs"])
            if image_path is None:
                continue
            mask_paths = [
                path for per_image in masks_by_type.values()
                for path in per_image.get(image_id, [])
            ]
            if not mask_paths:
                continue
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                original_size = (image.height, image.width)
            target = load_union_mask(mask_paths, original_size)
            x, class_maps, logits_np, probs = forward_image(image)
            prediction = int(np.argmax(logits_np))
            original_prob = float(probs[prediction])

            evidence_grid, _ = channel_evidence(
                class_maps, logits_np, args.channel_rule, true_label=None
            )
            def for_scoring(grid):
                up = upsample_normalize(grid, (img_size, img_size))
                full = Image.fromarray(up).resize(image.size, Image.Resampling.BILINEAR)
                return postprocess_evidence(np.array(full), np.asarray(image), args.smooth_sigma)

            evidence_full = for_scoring(evidence_grid)
            prediction_mask = evidence_full >= EVIDENCE_THRESHOLD
            precision, sensitivity, dice = pixel_metrics(prediction_mask, target)
            topk, k = topk_patch_precision(evidence_grid, target)

            want_figure = image_id in figure_ids
            row = {
                "dataset": "ddr", "image_id": image_id,
                "gt_label": f"{int(target.sum())}px", "predicted_grade": prediction,
                "precision": "" if precision is None else f"{precision:.4f}",
                "sensitivity": "" if sensitivity is None else f"{sensitivity:.4f}",
                "topk_patch_precision": "" if topk is None else f"{topk:.4f}",
                "topk_patches": k,
                "dice": "" if dice is None else f"{dice:.4f}",
                "deletion_auc": "",
                "overlay": "", "strip": "", "panel": "",
            }

            if args.method == "both":
                patches, pixels, logit = contributions(model, x, prediction)
                positive = np.maximum(pixels, 0)
                native_full = for_scoring(positive)
                scores = pixel_metrics(native_full >= EVIDENCE_THRESHOLD, target)
                for key, value in zip(("precision", "sensitivity", "dice"), scores):
                    row["native_" + key] = "" if value is None else f"{value:.4f}"
                # Use the same number of occlusion cells for both explanations.
                native_grid = F.adaptive_avg_pool2d(
                    torch.from_numpy(positive)[None, None], evidence_grid.shape
                )[0, 0].numpy()
                native_topk, _ = topk_patch_precision(native_grid, target)
                row["native_topk_patch_precision"] = "" if native_topk is None else f"{native_topk:.4f}"
                if want_figure:
                    path = ddr_dir / f"{image_id}_comparison.png"
                    save_comparison(path, image, prediction, patches, pixels, logit, model.logit_bias)
                    row["comparison"] = str(path)
                    row["raw_maps"] = str(path.with_suffix(".npz"))
                    save_overlay(native_full, np.asarray(image), ddr_dir / f"{image_id}_native.png")
                    if args.deletion_steps > 0:
                        curve, auc = deletion_curve(
                            model, x, native_grid, args.deletion_steps, original_prob, prediction
                        )
                        native_curves[image_id] = curve
                        row["native_deletion_auc"] = f"{auc:.4f}"
                        row["native_deletion_curve"] = "|".join(f"{p:.4f}" for p in curve)

            if want_figure:
                save_overlay(evidence_full, np.asarray(image),
                             ddr_dir / f"{image_id}_overlay.png")
                save_strip(np.asarray(image), evidence_full, target,
                           ddr_dir / f"{image_id}_strip.png",
                           prediction, dataset="DDR", max_side=args.strip_max_side)
                save_panel(np.asarray(image), evidence_full, class_maps, target,
                           ddr_dir / f"{image_id}_panel.png",
                           image_id, row["gt_label"], prediction)
                row["overlay"] = str(ddr_dir / f"{image_id}_overlay.png")
                row["strip"] = str(ddr_dir / f"{image_id}_strip.png")
                row["panel"] = str(ddr_dir / f"{image_id}_panel.png")

                if args.deletion_steps > 0:
                    curve, auc = deletion_curve(
                        model, x, evidence_grid, args.deletion_steps, original_prob, prediction
                    )
                    row["deletion_auc"] = f"{auc:.4f}"
                    row["deletion_curve"] = "|".join(f"{p:.4f}" for p in curve)
                    deletion_curves[image_id] = curve
            rows.append(row)
            if index % 50 == 0 or index == len(ordered):
                print(f"Scored {index}/{len(ordered)}")
    finally:
        hook.remove()

    index_path = heatmap_root / "heatmap_index.csv"
    if rows:
        fieldnames = sorted({key for row in rows for key in row})
        with index_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Aggregate DDR metrics overall and by predicted grade.
    summary = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "img_size": img_size,
        "channel_rule": args.channel_rule,
        "method": args.method,
        "native_method": ("Signed six-channel input times B-cos dynamic weights. "
                          "Positive part for localization.") if args.method == "both" else None,
        "deletion_auc_definition": "1 - AUC of original predicted grade probability, figure subset only",
        "channel_rule_note": "Use the identical rule for SoftCAM, Sparse Activation, and B-cos heatmaps.",
        "evidence_method": (
            "Single grade channel from the B-cos 1x1 classifier conv (model.fc, positive "
            "part only), bilinearly upsampled, max-normalized per image. Input is the "
            "6-channel RGB + inverted-RGB B-cos preprocessing with no normalization. DDR "
            "masks are used only for scoring; nothing trains on DDR."
        ),
        "alignment_note": (
            "Image preprocessing is resize-only (no crop); masks are kept at the original "
            "resolution with nearest-neighbour resize where needed, so heatmap and mask align."
        ),
        "threshold": EVIDENCE_THRESHOLD,
        "fundus_masked": True,
        "fundus_mask_note": (
            "Evidence is zeroed outside the detected retinal circle; the black "
            "surround and image-border patches carry artifact evidence."
        ),
        "smooth_sigma": args.smooth_sigma,
        "topk_patch_definition": (
            f"A {PATCH_POSITIVE_FRACTION:.0%}-lesion-covered patch is positive; k = number of "
            "positive patches; precision = fraction of the top-k evidence patches that are positive."
        ),
        "deletion_occlusion": (
            f"Gray fill {OCCLUSION_FILL} (self-consistent in the 6-channel input); "
            "patches occluded in descending evidence order."
        ),
        "ddr_scored_images": sum(1 for r in rows if r["precision"] or r["dice"]),
        "ddr_figure_images": sum(1 for r in rows if r["strip"]),
    }

    def metric_values(metric):
        return [float(r[metric]) for r in rows if r.get(metric)]

    metrics = ["precision", "sensitivity", "topk_patch_precision", "dice", "deletion_auc"]
    if args.method == "both":
        metrics += ["native_" + name for name in metrics]
    for metric in metrics:
        values = metric_values(metric)
        if values:
            summary[f"ddr_mean_{metric}"] = float(np.mean(values))
    by_grade_rows = defaultdict(list)
    for r in rows:
        by_grade_rows[r["predicted_grade"]].append(r)
    summary["ddr_by_predicted_grade"] = {
        str(grade): {
            "images": len(group),
            **{
                f"mean_{metric}": float(np.mean([float(r[metric]) for r in group if r.get(metric)]))
                for metric in metrics
                if any(r.get(metric) for r in group)
            },
        }
        for grade, group in sorted(by_grade_rows.items())
    }

    summary_path = heatmap_root / "heatmap_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"Scored {summary['ddr_scored_images']} DDR images, "
          f"{summary['ddr_figure_images']} overlay figures.")
    print(f"Index: {index_path}")
    print(f"Summary: {summary_path}")

    # --- Deletion-curve plot ------------------------------------------------
    if deletion_curves:
        matrix = np.array([deletion_curves[key] for key in sorted(deletion_curves)])
        xs = np.linspace(0.0, 1.0, matrix.shape[1])
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(xs, matrix.mean(axis=0), marker="o",
                label=f"BagNet patches (n={len(deletion_curves)})")
        if native_curves:
            ax.plot(xs, np.mean(list(native_curves.values()), axis=0), marker="s",
                    label="B-cos pixels pooled to patch grid")
        ax.fill_between(xs, np.percentile(matrix, 25, axis=0),
                        np.percentile(matrix, 75, axis=0), alpha=0.25)
        ax.set_xlabel("fraction of top evidence patches occluded")
        ax.set_ylabel("predicted-class confidence")
        ax.set_title("Deletion curve (mask-free sanity check)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(heatmap_root / "deletion_curve.png", dpi=140)
        plt.close(fig)
        print(f"Deletion curve plot: {heatmap_root / 'deletion_curve.png'}")

    # --- QWK on the DDR grading subset --------------------------------------
    if args.ddr_qwk:
        tables = [t for t in check_grading(layout["csv_files"])["tables"]
                  if t.get("label_column")]
        if not tables:
            print("DDR grading table not found in the mount; QWK skipped.")
        else:
            import pandas as pd
            from sklearn.metrics import cohen_kappa_score

            table = max(tables, key=lambda t: t["rows"])
            grading_df = pd.read_csv(table["file"], dtype=str)
            labels = {
                str(grading_df.iloc[i][table["id_column"]]).strip():
                    int(float(grading_df.iloc[i][table["label_column"]]))
                for i in range(len(grading_df))
                if 0 <= int(float(grading_df.iloc[i][table["label_column"]])) <= 4
            }
            batch_ids = [i for i in sorted(labels) if find_image_for(i, layout["image_dirs"])]
            print(f"DDR QWK: predicting {len(batch_ids)} graded images "
                  f"(table: {table['file']})")
            y_true, y_pred = [], []
            batch = 8
            for start in range(0, len(batch_ids), batch):
                chunk = batch_ids[start:start + batch]
                tensors = []
                for image_id in chunk:
                    path = find_image_for(image_id, layout["image_dirs"])
                    with Image.open(path) as source:
                        tensors.append(bcos_transform(source.convert("RGB"), img_size))
                x = torch.stack(tensors).to(device)
                with torch.inference_mode():
                    preds = model(x).argmax(dim=1).cpu().tolist()
                for image_id, pred in zip(chunk, preds):
                    y_true.append(labels[image_id])
                    y_pred.append(pred)
            qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
            acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
            summary["ddr_qwk"] = qwk
            summary["ddr_qwk_accuracy"] = acc
            summary["ddr_qwk_images"] = len(y_true)
            summary["ddr_qwk_table"] = table["file"]
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            print(f"DDR QWK (grading subset, {len(y_true)} images): {qwk:.4f}, "
                  f"accuracy {acc:.4f}")
            print("Report this QWK before reading any localization number.")


if __name__ == "__main__":
    main()

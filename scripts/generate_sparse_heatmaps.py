"""Generate interpretability heatmaps for a trained Sparse Activation BagNet run.

Protocol (fixed once, applies to every model in the comparison):

Step 1 - heatmap from the model alone (no DDR labels involved):
  1. Preprocess the image exactly like APTOS training (resize to the model's
     input size; no crop, so masks align trivially).
  2. Forward pass; BagNet-v2's final 1x1 convolution yields one spatial class
     map per grade (16x16 at 512 px input).
  3. Pick ONE channel by a fixed rule (--channel-rule, default: the predicted
     grade's map), keep only its positive part, upsample to image size.

Step 2 - score against DDR lesion masks (DDR is only a scoring set; nothing
  trains on it): masks are merged into one binary any-lesion mask, kept at the
  original resolution (nearest-neighbour resize when needed), and the heatmap
  is scored with pixel precision, sensitivity, top-k patch precision, and Dice,
  averaged over images and broken down by predicted grade.

Optional extras:
  --deletion-steps N: deletion curve (no mask needed): occlude the top-ranked
     patches of the heatmap in N increments and record the predicted-class
     confidence fall.
  --ddr-qwk: report the model's QWK on the DDR grading subset before any
     localization number is read (requires the DDR grading CSV in the mount).

Overlays of the heatmap with the mask outline are saved for inspection, so
visible misalignment can be caught before any score is trusted.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from munch import munchify
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPARSE_ROOT = PROJECT_ROOT / 'third_party' / 'interpretable-sparse-activation'
EVIDENCE_THRESHOLD = 0.5
# A 16x16 patch counts as lesion-positive if at least this fraction of its
# pixels is covered by the ground-truth mask.
PATCH_POSITIVE_FRACTION = 0.1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--run-dir', type=Path, default=None,
                        help='Sparse run directory; defaults to the newest completed run.')
    parser.add_argument('--out-dir', type=Path, default=None,
                        help='Where to write heatmaps. Defaults to <run-dir>/heatmaps; '
                             'pass a /kaggle/working path when the run dir is a '
                             'read-only mounted dataset.')
    parser.add_argument('--aptos-root', type=Path, default=None,
                        help='APTOS root with train.csv and train_images/.')
    parser.add_argument('--ddr-root', type=Path, default=None,
                        help='DDR root with lesion_segmentation/; auto-detected if omitted.')
    parser.add_argument('--channel-rule', choices=['predicted', 'true_grade', 'sum_positive'],
                        default='predicted',
                        help='Which grade channel becomes the heatmap. Use the SAME rule '
                             'for every model in the paper. predicted: the predicted '
                             "grade's map (simplest). true_grade: the true grade's map "
                             'where a label exists. sum_positive: softmax-weighted sum of '
                             'positive-grade evidence.')
    parser.add_argument('--num-per-grade', type=int, default=4,
                        help='APTOS validation images sampled per grade (qualitative only).')
    parser.add_argument('--ddr-samples', type=int, default=6,
                        help='DDR images with saved mask-outline overlays.')
    parser.add_argument('--deletion-steps', type=int, default=10,
                        help='Deletion-curve increments; 0 disables the deletion test.')
    parser.add_argument('--ddr-qwk', action='store_true',
                        help='Also compute QWK on the DDR grading subset.')
    parser.add_argument('--score-all-ddr', action='store_true',
                        help='Score every annotated DDR image instead of only the sampled ones.')
    parser.add_argument('--smooth-sigma', type=float, default=0.0,
                        help='Gaussian sigma (pixels) applied to the upsampled heatmap '
                             'before fundus masking; purely cosmetic, scoring uses the '
                             'same processed map. 0 disables.')
    parser.add_argument('--strip-max-side', type=int, default=512,
                        help='Max panel side (pixels) for the SoftCAM-style strip figures.')
    parser.add_argument('--device', default=None, help='torch device; defaults to cuda if available.')
    return parser.parse_args()


def pick_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = run_dir / 'checkpoints'
    if not checkpoints.is_dir():
        return None
    for name in ('best_validation_weights_kappa.pt', 'final_weights.pt'):
        candidate = checkpoints / name
        if candidate.is_file():
            return candidate
    alternatives = sorted(checkpoints.glob('best_validation_weights_*.pt'))
    return alternatives[0] if alternatives else None


def run_status(run_dir: Path) -> str:
    metrics_path = run_dir / 'metrics.json'
    if not metrics_path.is_file():
        return 'no metrics.json'
    try:
        status = json.loads(metrics_path.read_text()).get('status')
    except (OSError, json.JSONDecodeError):
        return 'unreadable metrics.json'
    return status or 'metrics.json has no status'


def find_run_dir(results_root: Path, override: Path | None) -> Path:
    if override is not None:
        assert override.is_dir(), f'Run directory not found: {override}'
        assert pick_checkpoint(override) is not None, (
            f'No checkpoint found under {override / "checkpoints"}'
        )
        return override

    candidates = sorted(results_root.glob('sparse_activation_*'))
    assert candidates, (
        f'No sparse_activation_* run directories exist under {results_root} at all. '
        'Either the training session was reset (run artifacts live only in '
        '/kaggle/working while the notebook session is alive) or the launcher '
        'wrote them elsewhere; pass --run-dir to point at the folder that holds '
        'checkpoints/best_validation_weights_kappa.pt.'
    )

    # Rank: completed non-smoke > non-smoke with checkpoint > smoke with checkpoint.
    tiers = ([], [], [])
    for run_dir in candidates:
        checkpoint = pick_checkpoint(run_dir)
        status = run_status(run_dir)
        is_smoke = 'smoke' in run_dir.name
        print(f'  found {run_dir.name}: status={status}, '
              f'checkpoint={checkpoint.name if checkpoint else "NONE"}')
        if checkpoint is None:
            continue
        if not is_smoke and status == 'completed':
            tiers[0].append(run_dir)
        elif not is_smoke:
            tiers[1].append(run_dir)
        else:
            tiers[2].append(run_dir)

    for tier in tiers:
        if tier:
            chosen = max(tier, key=lambda p: p.stat().st_mtime)
            if tier is not tiers[0]:
                print(f'WARNING: no completed non-smoke run found; using {chosen.name} '
                      f'(status: {run_status(chosen)}).')
            return chosen

    raise SystemExit(
        f'Run directories exist under {results_root} but none contains a usable '
        'checkpoint (best_validation_weights_kappa.pt, best_validation_weights_*.pt, '
        'or final_weights.pt inside checkpoints/). Pass --run-dir explicitly, or '
        're-list the folder contents to see what the run produced.'
    )


def find_aptos_root(project_root: Path, override: Path | None) -> Path | None:
    candidates = []
    if override is not None:
        candidates.append(override)
    import os
    env_root = os.environ.get('MICCAI_DATA_ROOT')
    if env_root:
        candidates.append(Path(env_root))
    kaggle_input = Path('/kaggle/input')
    if kaggle_input.is_dir():
        candidates.extend(sorted(kaggle_input.glob('competitions/aptos2019-blindness-detection')))
        candidates.extend(sorted(kaggle_input.glob('aptos2019-blindness-detection')))
    candidates.append(project_root / 'data' / 'aptos')
    for candidate in candidates:
        if (candidate / 'train.csv').is_file() and (candidate / 'train_images').is_dir():
            return candidate
    return None


def find_ddr_root(override: Path | None) -> Path | None:
    if override is not None:
        assert (override / 'lesion_segmentation').is_dir(), (
            f'DDR root must contain lesion_segmentation/: {override}'
        )
        return override
    kaggle_input = Path('/kaggle/input')
    if not kaggle_input.is_dir():
        return None
    roots = [
        p for p in kaggle_input.iterdir()
        if p.is_dir() and (p / 'lesion_segmentation').is_dir()
    ]
    return roots[0] if len(roots) == 1 else None


def load_model(run_dir: Path, device):
    config_path = run_dir / 'checkpoints' / 'aptos.yaml'
    assert config_path.is_file(), f'Run config not found: {config_path}'
    cfg = munchify(yaml.safe_load(config_path.read_text()))
    cfg.base.device = device
    cfg.train.pretrained = False
    cfg.train.checkpoint = None

    sys.path.insert(0, str(SPARSE_ROOT))
    from modules.builder import generate_model

    model = generate_model(cfg)
    checkpoint_path = run_dir / 'checkpoints' / 'best_validation_weights_kappa.pt'
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    if state and all(key.startswith('module.') for key in state):
        state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, cfg, checkpoint_path


# ---------------------------------------------------------------------------
# Evidence map (Step 1: model only)
# ---------------------------------------------------------------------------

def channel_evidence(class_maps, logits, rule, true_label=None):
    """Pick ONE grade channel by the fixed rule, at the native patch grid.

    class_maps: (5, gh, gw) numpy, logits: (5,) numpy.
    Returns (evidence grid gh x gw, predicted grade, grid shape).
    """
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    prediction = int(np.argmax(logits))
    if rule == 'predicted':
        channel = class_maps[prediction]
    elif rule == 'true_grade':
        assert true_label is not None, 'true_grade rule needs a label'
        channel = class_maps[int(true_label)]
    elif rule == 'sum_positive':
        weights = probs[1:]
        channel = (np.maximum(class_maps[1:], 0.0) * weights[:, None, None]).sum(axis=0)
    else:
        raise ValueError(f'Unknown channel rule: {rule}')
    return np.maximum(channel, 0.0), prediction


def upsample_normalize(evidence_grid, out_size):
    """Positive part -> bilinear upsample to out_size -> per-image max normalize."""
    tensor = torch.from_numpy(evidence_grid).float()[None, None]
    up = F.interpolate(tensor, size=out_size, mode='bilinear', align_corners=False)[0, 0].numpy()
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


def topk_patch_precision(evidence_grid, target_mask, image_size):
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


def deletion_curve(model, x, evidence_grid, capture, steps, original_prob):
    """Occlude patches in descending evidence order with the normalized dataset
    mean (zeros in normalized space); record predicted-class confidence."""
    gh, gw = evidence_grid.shape
    _, _, height, width = x.shape
    patch_h, patch_w = height // gh, width // gw
    order = np.argsort(evidence_grid.reshape(-1))[::-1]
    total = gh * gw
    probs = [original_prob]
    for i in range(1, steps + 1):
        count = int(round(i * total / steps))
        x_occluded = x.clone()
        for flat in order[:count]:
            r, c = divmod(int(flat), gw)
            x_occluded[:, :, r * patch_h:(r + 1) * patch_h, c * patch_w:(c + 1) * patch_w] = 0.0
        with torch.inference_mode():
            capture.pop('maps', None)
            logits = model(x_occluded)
            capture.pop('maps', None)
            prob = torch.softmax(logits, dim=1)[0, int(logits.argmax(dim=1))].item()
        probs.append(prob)
    # Area above the confidence curve, normalized to [0, 1]: higher = evidence
    # regions genuinely drive the prediction.
    xs = np.linspace(0.0, 1.0, steps + 1)
    auc = float(1.0 - np.trapezoid(probs, xs))
    return probs, auc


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
               dataset='DDR', max_side=512):
    """Same three-panel strip format as generate_softcam_ddr_heatmaps.py:
    fundus image | JET evidence overlay (+ lesion outline) | union mask."""
    import cv2

    heatmap_u8 = np.clip(evidence * 255, 0, 255).astype(np.uint8)
    color_map = cv2.cvtColor(cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET),
                             cv2.COLOR_BGR2RGB)
    if color_map.shape[:2] != image_rgb.shape[:2]:
        color_map = cv2.resize(color_map, (image_rgb.shape[1], image_rgb.shape[0]))
    blended = cv2.addWeighted(image_rgb, 0.58, color_map, 0.42, 0)

    outline_title = 'positive evidence'
    if gt_mask is not None:
        contours, _ = cv2.findContours(
            gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(blended, contours, -1, (0, 255, 0), thickness=2)
        outline_title += ' + lesion outline'

    panels = [
        add_title(resize_panel(image_rgb, max_side), f'{dataset} fundus image'),
        add_title(resize_panel(blended, max_side),
                  f'Predicted grade {prediction}: {outline_title}'),
    ]
    if gt_mask is not None:
        mask_panel = np.where(gt_mask[..., None],
                              np.array([255, 255, 255], dtype=np.uint8), 0)
        panels.append(add_title(resize_panel(mask_panel, max_side),
                                f'{dataset} union lesion mask'))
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
    axes[0, 0].set_title('original')
    axes[1, 0].axis('off')

    axes[0, 1].imshow(image_rgb)
    axes[0, 1].imshow(evidence, cmap='jet', alpha=0.5, vmin=0, vmax=1)
    axes[0, 1].set_title('heatmap (positive part)')
    axes[1, 1].imshow(evidence, cmap='jet', vmin=0, vmax=1)
    axes[1, 1].set_title('heatmap')

    for offset, grade in enumerate(range(1, grade_maps.shape[0]), start=2):
        grade_map = grade_maps[grade]
        span = max(abs(float(grade_map.min())), abs(float(grade_map.max())), 1e-8)
        for row in range(2):
            ax = axes[row, offset]
            ax.imshow(image_rgb if row == 0 else grade_map,
                      cmap=None if row == 0 else 'RdBu_r',
                      vmin=-span if row == 1 else None,
                      vmax=span if row == 1 else None)
            if row == 0:
                ax.imshow(grade_map, cmap='RdBu_r', alpha=0.5, vmin=-span, vmax=span)
            ax.set_title(f'grade {grade} map' + (' overlay' if row == 0 else ''))

    if gt_mask is not None:
        for ax in (axes[0, 1], axes[1, 1]):
            ax.contour(gt_mask.astype(float), levels=[0.5], colors='lime', linewidths=1.5)

    fig.suptitle(f'{image_id}  gt={gt_label}  pred={prediction}', fontsize=11)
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
            mask = np.asarray(image.convert('L')) > 0
        if mask.shape != (height, width):
            mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
            mask = np.asarray(
                mask_image.resize((width, height), Image.Resampling.NEAREST)
            ) > 0
        union |= mask
    return union


# ---------------------------------------------------------------------------
# APTOS split (identical to data/builder.generate_dataset_aptos)
# ---------------------------------------------------------------------------

def aptos_val_split(cfg, aptos_root: Path):
    import pandas as pd

    df = pd.read_csv(aptos_root / cfg.aptos.train_csv)
    labels = [int(value) for value in df[cfg.aptos.label_column].tolist()]
    generator = torch.Generator().manual_seed(int(cfg.base.random_seed))
    indices = torch.randperm(len(df), generator=generator).tolist()
    train_fraction = float(cfg.aptos.train_fraction)
    train_size = min(max(int(train_fraction * len(indices)), 1), len(indices) - 1)
    val_indices = indices[train_size:]
    image_dir = aptos_root / cfg.aptos.image_dir
    extension = cfg.aptos.image_extension
    entries = []
    for index in val_indices:
        image_id = str(df.iloc[index][cfg.aptos.id_column])
        filename = image_id if Path(image_id).suffix else image_id + extension
        entries.append((image_id, labels[index], image_dir / filename))
    return entries


def sample_per_grade(entries, num_per_grade):
    by_grade = defaultdict(list)
    for image_id, label, path in entries:
        by_grade[label].append((image_id, label, path))
    sampled = []
    for grade in sorted(by_grade):
        sampled.extend(sorted(by_grade[grade])[:num_per_grade])
    return sampled


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    project_root = args.project_root.resolve()
    results_root = project_root / 'results'
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    run_dir = find_run_dir(results_root, args.run_dir)
    heatmap_root = args.out_dir.resolve() if args.out_dir else run_dir / 'heatmaps'
    heatmap_root.mkdir(parents=True, exist_ok=True)
    print(f'Run directory: {run_dir}')
    print(f'Heatmaps output: {heatmap_root}')
    print(f'Channel rule: {args.channel_rule} (use the same rule for every model)')

    model, cfg, checkpoint_path = load_model(run_dir, device)
    image_size = int(cfg.data.input_size)
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg.data.mean, std=cfg.data.std),
    ])

    spatial_maps = {}

    def capture_class_maps(_module, _inputs, output):
        spatial_maps['maps'] = output

    hook = model.conv2.register_forward_hook(capture_class_maps)
    rows = []

    try:
        # --- APTOS validation samples (qualitative only, no scoring) ---------
        aptos_root = find_aptos_root(project_root, args.aptos_root)
        if aptos_root is None:
            print('APTOS root not found; skipping APTOS heatmaps.')
        else:
            aptos_dir = heatmap_root / 'aptos'
            aptos_dir.mkdir(exist_ok=True)
            entries = sample_per_grade(aptos_val_split(cfg, aptos_root), args.num_per_grade)
            print(f'APTOS val samples: {len(entries)} from {aptos_root}')
            for image_id, label, image_path in entries:
                if not image_path.is_file():
                    print(f'  missing image, skipped: {image_path}')
                    continue
                with Image.open(image_path) as source:
                    image = source.convert('RGB')
                    original_size = (image.height, image.width)
                x = transform(image).unsqueeze(0).to(device)
                with torch.inference_mode():
                    logits = model(x)
                    class_maps = spatial_maps.pop('maps')[0].float().cpu().numpy()
                evidence_grid, prediction = channel_evidence(
                    class_maps, logits[0].float().cpu().numpy(), args.channel_rule,
                    true_label=label,
                )
                evidence = upsample_normalize(evidence_grid, original_size)
                evidence = postprocess_evidence(evidence, np.asarray(image), args.smooth_sigma)
                save_strip(np.asarray(image), evidence, None,
                           aptos_dir / f'{image_id}_gt{label}_pred{prediction}_strip.png',
                           prediction, dataset='APTOS', max_side=args.strip_max_side)
                save_overlay(evidence, np.asarray(image),
                             aptos_dir / f'{image_id}_gt{label}_pred{prediction}_overlay.png')
                save_panel(np.asarray(image), evidence, class_maps, None,
                           aptos_dir / f'{image_id}_gt{label}_pred{prediction}_panel.png',
                           image_id, label, prediction)
                rows.append({
                    'dataset': 'aptos_val', 'image_id': image_id,
                    'gt_label': label, 'predicted_grade': prediction,
                    'precision': '', 'sensitivity': '', 'topk_patch_precision': '',
                    'dice': '', 'deletion_auc': '',
                    'overlay': str(aptos_dir / f'{image_id}_gt{label}_pred{prediction}_overlay.png'),
                    'panel': str(aptos_dir / f'{image_id}_gt{label}_pred{prediction}_panel.png'),
                })
            print(f'APTOS heatmaps saved to {aptos_dir}')

        # --- DDR: heatmaps + scoring against lesion masks ---------------------
        ddr_root = find_ddr_root(args.ddr_root)
        if ddr_root is None:
            print('DDR root with lesion_segmentation/ not found; skipping DDR heatmaps.')
        else:
            sys.path.insert(0, str(project_root / 'scripts'))
            from check_ddr_kaggle import collect_masks, discover, find_image_for

            ddr_dir = heatmap_root / 'ddr'
            ddr_dir.mkdir(exist_ok=True)
            layout = discover(str(ddr_root))
            masks_by_type = collect_masks(layout['mask_dirs'])
            image_ids = set()
            for per_image in masks_by_type.values():
                image_ids.update(per_image)
            ordered = sorted(image_ids)
            if args.score_all_ddr:
                sampled_ids = ordered
            else:
                step = max(1, len(ordered) // args.ddr_samples)
                sampled_ids = ordered[::step][: args.ddr_samples]
            print(f'DDR images to score: {len(sampled_ids)} of {len(ordered)} annotated '
                  f'(from {ddr_root}); masks used for scoring only, nothing trains on DDR.')

            for index, image_id in enumerate(sampled_ids, start=1):
                image_path = find_image_for(image_id, layout['image_dirs'])
                if image_path is None:
                    print(f'  no image found for {image_id}, skipped')
                    continue
                mask_paths = [
                    path for per_image in masks_by_type.values()
                    for path in per_image.get(image_id, [])
                ]
                if not mask_paths:
                    continue
                with Image.open(image_path) as source:
                    image = source.convert('RGB')
                    original_size = (image.height, image.width)
                target = load_union_mask(mask_paths, original_size)
                x = transform(image).unsqueeze(0).to(device)

                with torch.inference_mode():
                    spatial_maps.pop('maps', None)
                    logits = model(x)
                    class_maps = spatial_maps.pop('maps')[0].float().cpu().numpy()
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                    prediction = int(np.argmax(logits[0].cpu().numpy()))
                    original_prob = float(probs[prediction])

                evidence_grid, _ = channel_evidence(
                    class_maps, logits[0].float().cpu().numpy(), args.channel_rule,
                    true_label=None,
                )
                # Heatmap at model input resolution for the saved images...
                evidence_input = upsample_normalize(
                    evidence_grid, (int(cfg.data.input_size), int(cfg.data.input_size))
                )
                # ...and rescaled to the original size for scoring against masks.
                evidence_full = np.asarray(
                    Image.fromarray(np.uint8(evidence_input * 255)).resize(
                        (original_size[1], original_size[0]), Image.Resampling.BILINEAR
                    )
                ).astype(np.float32) / 255.0
                evidence_full = postprocess_evidence(
                    evidence_full, np.asarray(image), args.smooth_sigma
                )
                prediction_mask = evidence_full >= EVIDENCE_THRESHOLD
                precision, sensitivity, dice = pixel_metrics(prediction_mask, target)
                topk, k = topk_patch_precision(
                    evidence_grid, target, (original_size[0], original_size[1])
                )

                row = {
                    'dataset': 'ddr', 'image_id': image_id,
                    'gt_label': f'{int(target.sum())}px', 'predicted_grade': prediction,
                    'precision': '' if precision is None else f'{precision:.4f}',
                    'sensitivity': '' if sensitivity is None else f'{sensitivity:.4f}',
                    'topk_patch_precision': '' if topk is None else f'{topk:.4f}',
                    'dice': '' if dice is None else f'{dice:.4f}',
                    'deletion_auc': '',
                    'overlay': str(ddr_dir / f'{image_id}_overlay.png'),
                    'panel': str(ddr_dir / f'{image_id}_panel.png'),
                }

                if args.deletion_steps > 0:
                    curve, auc = deletion_curve(
                        model, x, evidence_grid, spatial_maps, args.deletion_steps, original_prob
                    )
                    row['deletion_auc'] = f'{auc:.4f}'
                    row['deletion_curve'] = '|'.join(f'{p:.4f}' for p in curve)
                rows.append(row)

                save_overlay(evidence_full, np.asarray(image),
                             ddr_dir / f'{image_id}_overlay.png')
                save_strip(np.asarray(image), evidence_full, target,
                           ddr_dir / f'{image_id}_strip.png',
                           prediction, dataset='DDR', max_side=args.strip_max_side)
                save_panel(np.asarray(image), evidence_full, class_maps, target,
                           ddr_dir / f'{image_id}_panel.png',
                           image_id, row['gt_label'], prediction)
                if index % 25 == 0 or index == len(sampled_ids):
                    print(f'  scored {index}/{len(sampled_ids)}')
            print(f'DDR heatmaps saved to {ddr_dir}')
    finally:
        hook.remove()

    index_path = heatmap_root / 'heatmap_index.csv'
    if rows:
        fieldnames = sorted({key for row in rows for key in row})
        with index_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Aggregate DDR metrics overall and by predicted grade.
    summary = {
        'run_dir': str(run_dir),
        'checkpoint': str(checkpoint_path),
        'device': str(device),
        'channel_rule': args.channel_rule,
        'channel_rule_note': 'Use the identical rule for SoftCAM and B-cos heatmaps.',
        'evidence_method': (
            'Single grade channel from the BagNet-v2 final 1x1 conv (positive part only), '
            'bilinearly upsampled, max-normalized per image. DDR masks are used only for '
            'scoring; nothing trains on DDR.'
        ),
        'alignment_note': (
            'Image preprocessing is resize-only (no crop); masks are kept at the original '
            'resolution with nearest-neighbour resize where needed, so heatmap and mask align.'
        ),
        'threshold': EVIDENCE_THRESHOLD,
        'fundus_masked': True,
        'fundus_mask_note': (
            'Evidence is zeroed outside the detected retinal circle; the black '
            'surround and image-border patches carry artifact evidence.'
        ),
        'smooth_sigma': args.smooth_sigma,
        'topk_patch_definition': (
            f'A {PATCH_POSITIVE_FRACTION:.0%}-lesion-covered patch is positive; k = number of '
            'positive patches; precision = fraction of the top-k evidence patches that are positive.'
        ),
        'aptos_samples': sum(1 for r in rows if r['dataset'] == 'aptos_val'),
        'ddr_scored_images': sum(1 for r in rows if r['dataset'] == 'ddr'),
    }

    def metric_rows(dataset, metric):
        return [float(r[metric]) for r in rows if r['dataset'] == dataset and r.get(metric)]

    ddr_rows = [r for r in rows if r['dataset'] == 'ddr']
    for metric in ('precision', 'sensitivity', 'topk_patch_precision', 'dice', 'deletion_auc'):
        values = metric_rows('ddr', metric)
        if values:
            summary[f'ddr_mean_{metric}'] = float(np.mean(values))
    by_grade = defaultdict(list)
    for r in ddr_rows:
        by_grade[r['predicted_grade']].append(r)
    summary['ddr_by_predicted_grade'] = {
        str(grade): {
            'images': len(group),
            **{
                f'mean_{metric}': float(np.mean([float(r[metric]) for r in group if r.get(metric)]))
                for metric in ('precision', 'sensitivity', 'topk_patch_precision', 'dice')
                if any(r.get(metric) for r in group)
            },
        }
        for grade, group in sorted(by_grade.items())
    }

    summary_path = heatmap_root / 'heatmap_summary.json'
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        previous.update(summary)
        summary = previous
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    print(f"Scored {summary['ddr_scored_images']} DDR images "
          f"({summary['aptos_samples']} APTOS qualitative samples).")
    print(f'Index: {index_path}')
    print(f'Summary: {summary_path}')

    # --- Optional: deletion-curve plot ------------------------------------
    if args.deletion_steps > 0:
        curves = [
            [float(p) for p in r['deletion_curve'].split('|')]
            for r in ddr_rows if r.get('deletion_curve')
        ]
        if curves:
            matrix = np.array(curves)
            xs = np.linspace(0.0, 1.0, matrix.shape[1])
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(xs, matrix.mean(axis=0), marker='o',
                    label=f'mean over {len(curves)} images')
            ax.fill_between(xs, np.percentile(matrix, 25, axis=0),
                            np.percentile(matrix, 75, axis=0), alpha=0.25)
            ax.set_xlabel('fraction of top evidence patches occluded')
            ax.set_ylabel('predicted-class confidence')
            ax.set_title('Deletion curve (mask-free sanity check)')
            ax.legend()
            fig.tight_layout()
            fig.savefig(heatmap_root / 'deletion_curve.png', dpi=140)
            plt.close(fig)
            print(f'Deletion curve plot: {heatmap_root / "deletion_curve.png"}')

    # --- Optional: QWK on the DDR grading subset ---------------------------
    if args.ddr_qwk and ddr_root is not None:
        from check_ddr_kaggle import check_grading

        tables = [t for t in check_grading(layout['csv_files'])['tables']
                  if t.get('label_column')]
        if not tables:
            print('DDR grading table not found in the mount; QWK skipped.')
        else:
            import pandas as pd
            from sklearn.metrics import cohen_kappa_score

            table = max(tables, key=lambda t: t['rows'])
            grading_df = pd.read_csv(table['file'])
            labels = {
                str(grading_df.iloc[i][table['id_column']]).strip():
                    int(float(grading_df.iloc[i][table['label_column']]))
                for i in range(len(grading_df))
                if 0 <= int(float(grading_df.iloc[i][table['label_column']])) <= 4
            }
            y_true, y_pred = [], []
            batch_ids = [i for i in labels if find_image_for(i, layout['image_dirs'])]
            print(f'DDR QWK: predicting {len(batch_ids)} graded images '
                  f'(table: {table["file"]})')
            for start in range(0, len(batch_ids), 8):
                chunk = batch_ids[start:start + 8]
                tensors = []
                for image_id in chunk:
                    path = find_image_for(image_id, layout['image_dirs'])
                    with Image.open(path) as source:
                        tensors.append(transform(source.convert('RGB')))
                x = torch.stack(tensors).to(device)
                with torch.inference_mode():
                    preds = model(x).argmax(dim=1).cpu().tolist()
                for image_id, pred in zip(chunk, preds):
                    y_true.append(labels[image_id])
                    y_pred.append(pred)
            qwk = float(cohen_kappa_score(y_true, y_pred, weights='quadratic'))
            acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
            summary['ddr_qwk'] = qwk
            summary['ddr_qwk_accuracy'] = acc
            summary['ddr_qwk_images'] = len(y_true)
            summary['ddr_qwk_table'] = table['file']
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
            print(f'DDR QWK (grading subset, {len(y_true)} images): {qwk:.4f}, accuracy {acc:.4f}')


if __name__ == '__main__':
    main()

"""Generate interpretability heatmaps for a trained Sparse Activation BagNet run.

The BagNet-v2 classifier produces one spatial class map per grade from its final
1x1 convolution, so the evidence heatmap is a property of the architecture
(no Grad-CAM needed). This script saves, for sampled images:

- a JET overlay of the any-lesion evidence map on the original image
  (same style as the SoftCAM heatmap output),
- a panel with the original image, the evidence overlay, the ground-truth
  lesion contour (DDR only), and the four positive-grade maps.

Images come from two sources:
- APTOS validation split (same deterministic seed-42 split as training),
  balanced across grades: qualitative grading behaviour.
- DDR annotated images with lesion ground-truth masks: qualitative
  localization, directly comparable with the Dice metric and with the
  other baselines' heatmaps on the same images.

Run from the project root, e.g. on Kaggle:
    python scripts/generate_sparse_heatmaps.py --num-per-grade 4 --ddr-samples 8
"""

import argparse
import csv
import json
import sys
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--run-dir', type=Path, default=None,
                        help='Sparse run directory; defaults to the newest completed run.')
    parser.add_argument('--aptos-root', type=Path, default=None,
                        help='APTOS root with train.csv and train_images/.')
    parser.add_argument('--ddr-root', type=Path, default=None,
                        help='DDR root with lesion_segmentation/; auto-detected if omitted.')
    parser.add_argument('--num-per-grade', type=int, default=4,
                        help='APTOS validation images sampled per grade.')
    parser.add_argument('--ddr-samples', type=int, default=8,
                        help='DDR annotated images sampled.')
    parser.add_argument('--device', default=None, help='torch device; defaults to cuda if available.')
    return parser.parse_args()


def find_run_dir(results_root: Path, override: Path | None) -> Path:
    if override is not None:
        assert override.is_dir(), f'Run directory not found: {override}'
        return override
    completed = []
    for run_dir in sorted(results_root.glob('sparse_activation_*')):
        if 'smoke' in run_dir.name:
            continue
        checkpoint = run_dir / 'checkpoints' / 'best_validation_weights_kappa.pt'
        metrics_path = run_dir / 'metrics.json'
        if not checkpoint.is_file() or not metrics_path.is_file():
            continue
        try:
            status = json.loads(metrics_path.read_text()).get('status')
        except (OSError, json.JSONDecodeError):
            continue
        if status == 'completed':
            completed.append(run_dir)
    assert completed, (
        f'No completed non-smoke Sparse Activation run with a best-QWK checkpoint '
        f'found under {results_root}. Pass --run-dir to point at one explicitly.'
    )
    return max(completed, key=lambda p: p.stat().st_mtime)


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


def aptos_val_split(cfg, aptos_root: Path):
    """Rebuild the deterministic val split from data/builder.generate_dataset_aptos."""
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
    by_grade = {}
    for image_id, label, path in entries:
        by_grade.setdefault(label, []).append((image_id, label, path))
    sampled = []
    for grade in sorted(by_grade):
        sampled.extend(sorted(by_grade[grade])[:num_per_grade])
    return sampled


def evidence_and_maps(model, x, capture):
    logits = model(x)
    class_maps = capture.pop('maps')
    assert logits.shape[1] == 5 and class_maps.shape[1] == 5, (
        f'Expected five grade channels; got logits={tuple(logits.shape)}, '
        f'maps={tuple(class_maps.shape)}'
    )
    grade_weights = torch.softmax(logits, dim=1)[:, 1:]
    any_lesion = (F.relu(class_maps[:, 1:]) * grade_weights[:, :, None, None]).sum(dim=1, keepdim=True)
    any_lesion = F.interpolate(any_lesion, size=x.shape[-2:], mode='bilinear', align_corners=False)
    any_lesion = any_lesion[0, 0].float().cpu().numpy()
    max_score = float(any_lesion.max()) if any_lesion.size else 0.0
    if max_score > 0:
        any_lesion = any_lesion / max_score
    grade_maps = class_maps[0].float().cpu().numpy()
    prediction = int(logits.argmax(dim=1).item())
    return any_lesion, grade_maps, prediction


def save_overlay(evidence, image_rgb, out_path):
    import cv2

    heatmap = cv2.applyColorMap(np.uint8(255 * np.clip(evidence, 0, 1)), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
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
    axes[0, 1].set_title('any-lesion evidence')
    axes[1, 1].imshow(evidence, cmap='jet', vmin=0, vmax=1)
    axes[1, 1].set_title('evidence map')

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
        axes[1, 1].contour(gt_mask.astype(float), levels=[0.5], colors='lime', linewidths=1.5)
        axes[0, 1].contour(gt_mask.astype(float), levels=[0.5], colors='lime', linewidths=1.5)

    fig.suptitle(f'{image_id}  gt={gt_label}  pred={prediction}', fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def load_union_mask(mask_paths, original_size):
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


def dice_score(prediction, target):
    denominator = int(prediction.sum()) + int(target.sum())
    if denominator == 0:
        return None
    return 2.0 * int(np.logical_and(prediction, target).sum()) / denominator


def main():
    args = parse_args()
    project_root = args.project_root.resolve()
    results_root = project_root / 'results'
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    run_dir = find_run_dir(results_root, args.run_dir)
    heatmap_root = run_dir / 'heatmaps'
    heatmap_root.mkdir(parents=True, exist_ok=True)
    print(f'Run directory: {run_dir}')
    print(f'Heatmaps output: {heatmap_root}')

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
        # --- APTOS validation samples, balanced across grades -----------------
        aptos_root = find_aptos_root(project_root, args.aptos_root)
        if aptos_root is None:
            print('APTOS root not found; skipping APTOS heatmaps.')
        else:
            aptos_dir = heatmap_root / 'aptos'
            aptos_dir.mkdir(exist_ok=True)
            entries = sample_per_grade(
                aptos_val_split(cfg, aptos_root), args.num_per_grade
            )
            print(f'APTOS val samples: {len(entries)} from {aptos_root}')
            for image_id, label, image_path in entries:
                if not image_path.is_file():
                    print(f'  missing image, skipped: {image_path}')
                    continue
                with Image.open(image_path) as source:
                    image = source.convert('RGB')
                x = transform(image).unsqueeze(0).to(device)
                with torch.inference_mode():
                    evidence, grade_maps, prediction = evidence_and_maps(model, x, spatial_maps)
                save_overlay(evidence, np.asarray(image), aptos_dir / f'{image_id}_gt{label}_pred{prediction}_overlay.png')
                save_panel(
                    np.asarray(image), evidence, grade_maps, None,
                    aptos_dir / f'{image_id}_gt{label}_pred{prediction}_panel.png',
                    image_id, label, prediction,
                )
                rows.append({
                    'dataset': 'aptos_val', 'image_id': image_id,
                    'gt_label': label, 'predicted_grade': prediction, 'dice': '',
                    'overlay': str(aptos_dir / f'{image_id}_gt{label}_pred{prediction}_overlay.png'),
                    'panel': str(aptos_dir / f'{image_id}_gt{label}_pred{prediction}_panel.png'),
                })
            print(f'APTOS heatmaps saved to {aptos_dir}')

        # --- DDR annotated samples with lesion ground truth -------------------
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
            step = max(1, len(ordered) // args.ddr_samples)
            sampled_ids = ordered[::step][: args.ddr_samples]
            print(f'DDR samples: {len(sampled_ids)} of {len(ordered)} annotated images from {ddr_root}')
            for image_id in sampled_ids:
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
                    evidence, grade_maps, prediction = evidence_and_maps(model, x, spatial_maps)
                evidence_full = np.asarray(
                    Image.fromarray(np.uint8(evidence * 255)).resize(
                        (original_size[1], original_size[0]), Image.Resampling.BILINEAR
                    )
                ).astype(np.float32) / 255.0
                prediction_mask = evidence_full >= EVIDENCE_THRESHOLD
                dice = dice_score(prediction_mask, target)
                gt_label = f'{int(target.sum())}px'
                save_overlay(evidence_full, np.asarray(image), ddr_dir / f'{image_id}_overlay.png')
                save_panel(
                    np.asarray(image), evidence_full, grade_maps, target,
                    ddr_dir / f'{image_id}_panel.png', image_id, gt_label, prediction,
                )
                rows.append({
                    'dataset': 'ddr', 'image_id': image_id,
                    'gt_label': gt_label, 'predicted_grade': prediction,
                    'dice': '' if dice is None else f'{dice:.4f}',
                    'overlay': str(ddr_dir / f'{image_id}_overlay.png'),
                    'panel': str(ddr_dir / f'{image_id}_panel.png'),
                })
            print(f'DDR heatmaps saved to {ddr_dir}')
    finally:
        hook.remove()

    index_path = heatmap_root / 'heatmap_index.csv'
    if rows:
        with index_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        'run_dir': str(run_dir),
        'checkpoint': str(checkpoint_path),
        'device': str(device),
        'aptos_samples': sum(1 for r in rows if r['dataset'] == 'aptos_val'),
        'ddr_samples': sum(1 for r in rows if r['dataset'] == 'ddr'),
        'evidence_method': (
            'BagNet-v2 spatial class maps; positive-grade maps weighted by predicted '
            'grade probabilities, ReLU, upsampled, and max-normalized per image.'
        ),
        'ddr_threshold': EVIDENCE_THRESHOLD,
        'index': str(index_path) if rows else None,
    }
    (heatmap_root / 'heatmap_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f"Saved {summary['aptos_samples']} APTOS and {summary['ddr_samples']} DDR samples.")
    print(f'Index: {index_path}')


if __name__ == '__main__':
    main()

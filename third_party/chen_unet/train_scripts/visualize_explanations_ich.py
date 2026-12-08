"""
Visualize SegRDNet explanation maps for RSNA ICH (multi-label).

Fork of visualize_explanations.py for the ICH runs; the GradCAM machinery
(ClassNet / SelectedLogitTarget / lse3.check target layer) is unchanged from
the APTOS version. Differences driven by the multi-label task:

  - Probabilities are sigmoid per label, not softmax (each hemorrhage
    subtype is an independent binary problem).
  - The evidence-map figure shows rows for the ground-truth POSITIVE classes
    (up to two, the strongest-scoring first) plus the top-predicted class.
  - The GradCAM figure renders all label columns in model output order.
  - Image selection spreads the sample across positive classes so rare
    subtypes (epidural, intraventricular) are visible too.
  - CT normalization: mean/std 0.5 (matches train_ich.get_transforms).

Usage (Kaggle, from the repo root):
    python train_scripts/visualize_explanations_ich.py \
        --lse-checkpoint /kaggle/input/lse-run/segrdnet/<ts>/best_model.pth \
        --avg-checkpoint /kaggle/input/avg-run/segrdnet/<ts>/best_model.pth \
        --data-dir /kaggle/input/rsna-ich \
        --metadata-file labels.parquet \
        --num-images 4 \
        --mode both \
        --out-dir /kaggle/working/explanations_ich

GradCAM mode needs: pip install pytorch-grad-cam
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model_segrdnet import SegRDNet  # noqa: E402

try:
    from pytorch_grad_cam import GradCAM
    _GRADCAM_ERROR = None
except ImportError as exc:  # message is only fatal when GradCAM mode is used
    GradCAM = None
    _GRADCAM_ERROR = str(exc)

CT_MEAN = np.array([0.5, 0.5, 0.5])
CT_STD = np.array([0.5, 0.5, 0.5])
DEFAULT_LABEL_COLUMNS = ['epidural', 'intraparenchymal', 'intraventricular',
                         'subarachnoid', 'subdural', 'any']
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.dcm')


def read_metadata(path):
    if path.lower().endswith('.parquet'):
        return pd.read_parquet(path)
    return pd.read_csv(path)


class ICHDataset(Dataset):
    """Same layout as train_ich.ICHDataset, kept self-contained."""

    def __init__(self, df, img_dir, label_columns, img_id_column='ID',
                 img_name_column=None, img_ext='png', transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.label_columns = list(label_columns)
        self.img_id_column = img_id_column
        self.img_name_column = img_name_column
        self.img_ext = img_ext if img_ext.startswith('.') else '.' + img_ext
        self.transform = transform
        self._path_cache = {}

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, img_id):
        if img_id in self._path_cache:
            return self._path_cache[img_id]
        if self.img_name_column is not None:
            path = os.path.join(self.img_dir, str(img_id))
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Metadata image not found: {path}')
        else:
            preferred = os.path.join(self.img_dir, f'{img_id}{self.img_ext}')
            if os.path.isfile(preferred):
                path = preferred
            else:
                path = None
                for ext in IMG_EXTS:
                    candidate = os.path.join(self.img_dir, f'{img_id}{ext}')
                    if os.path.isfile(candidate):
                        path = candidate
                        break
                if path is None:
                    raise FileNotFoundError(f'No image for id {img_id} in {self.img_dir}')
        self._path_cache[img_id] = path
        return path

    def _load_image(self, path):
        if path.lower().endswith('.dcm'):
            import pydicom
            arr = pydicom.dcmread(path).pixel_array.astype(np.float32)
            lo, hi = np.percentile(arr, [1, 99])
            arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            return Image.fromarray((arr * 255).astype(np.uint8)).convert('RGB')
        return Image.open(path).convert('RGB')

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row[self.img_name_column] if self.img_name_column is not None \
            else row[self.img_id_column]
        image = self._load_image(self._resolve_path(img_id))
        if self.transform:
            image = self.transform(image)
        labels = torch.tensor(
            [float(row[c]) for c in self.label_columns], dtype=torch.float32)
        return image, labels


def get_transforms(img_size=512):
    """Validation transform - identical to train_ich.get_transforms('val')."""
    return T.Compose([
        T.Resize((img_size, img_size), antialias=False),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def load_state_flexible(checkpoint_path):
    """Accept best_model.pth (raw state_dict) or checkpoint.pt ({'model': ...})."""
    state = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(state, dict):
        for key in ('model', 'state_dict'):
            if key in state and isinstance(state[key], dict) and state[key]:
                state = state[key]
                break
    return {k[len('module.'):] if k.startswith('module.') else k: v
            for k, v in state.items()}


def load_model(pooling, checkpoint, device, num_classes):
    model = SegRDNet(embedding_dim=1024, num_classes=num_classes, pooling=pooling)
    model.load_state_dict(load_state_flexible(checkpoint))
    model.to(device).eval()
    return model


# =============================================================================
# Style 1: per-scale evidence maps via forward hooks
# =============================================================================

def capture_maps(model, x):
    """Run inference and capture the per-class evidence maps fc0..fc3."""
    maps = {}
    hooks = []
    x = x.to(next(model.parameters()).device)
    for name in ['fc0', 'fc1', 'fc2', 'fc3']:
        module = getattr(model, name, None)
        if module is None:
            continue

        def hook(_mod, _inp, out, _name=name):
            maps[_name] = out.detach()

        hooks.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            logits = model(x, eval_mode=False)
        return logits[0], maps
    finally:
        for h in hooks:
            h.remove()


def denormalize(image_tensor):
    img = image_tensor.permute(1, 2, 0).numpy() * CT_STD + CT_MEAN
    return np.clip(img, 0, 1)


def to_overlay(image_tensor, class_map):
    """Overlay a per-class evidence map (turbo colormap) on the image tensor."""
    img = denormalize(image_tensor)

    m = class_map.squeeze(0).cpu().numpy()          # (H, W)
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    m_resized = F.interpolate(
        torch.from_numpy(m)[None, None], size=img.shape[:2], mode='bilinear',
        align_corners=False,
    ).squeeze().numpy()

    heat = plt.get_cmap('turbo')(m_resized)[..., :3]
    return 0.55 * img + 0.45 * heat


def pick_figure_rows(label_vec, probs, label_names, max_true=2):
    """Rows to render: strongest true-positive classes, then top prediction."""
    rows = []
    positives = [c for c in range(len(label_names)) if label_vec[c] > 0]
    positives.sort(key=lambda c: -probs[c])
    for cls in positives[:max_true]:
        rows.append((cls, f'true+ {label_names[cls]}'))
    pred = int(probs.argmax())
    if all(cls != pred for cls, _ in rows):
        rows.append((pred, f'predicted {label_names[pred]}'))
    return rows or [(pred, f'predicted {label_names[pred]}')]


def visualize_maps(model, name, image, label_vec, probs, maps, out_dir, img_id, label_names):
    """Evidence-map figure: input + fc0..fc3, rows = true-positive / predicted class."""
    rows = pick_figure_rows(label_vec, probs, label_names)

    fig, axes = plt.subplots(len(rows), 5, figsize=(20, 4.25 * len(rows)))
    axes = np.atleast_2d(axes)
    if axes.shape[0] == 1:
        axes = axes.reshape(1, -1)

    gt_txt = ', '.join(label_names[c] for c in range(len(label_names)) if label_vec[c] > 0) or 'none'
    for row_i, (cls, tag) in enumerate(rows):
        axes[row_i, 0].imshow(denormalize(image))
        axes[row_i, 0].set_title(f'input (id {img_id})\n{tag}, p={probs[cls]:.3f}', fontsize=9)
        axes[row_i, 0].axis('off')
        for col, dec in enumerate(['fc0', 'fc1', 'fc2', 'fc3'], start=1):
            if dec not in maps:
                axes[row_i, col].axis('off')
                continue
            size = maps[dec].shape[-1]
            blended = to_overlay(image, maps[dec][:, cls])
            axes[row_i, col].imshow(blended)
            axes[row_i, col].set_title(f'{dec} map ({size}x{size})\n{tag}, p={probs[cls]:.3f}', fontsize=9)
            axes[row_i, col].axis('off')

    fig.suptitle(f'{name} pooling | evidence maps | image {img_id} | gt: {gt_txt}', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'{name}_maps_{img_id}.png'), dpi=140)
    plt.close(fig)


# =============================================================================
# Style 2: paper-style GradCAM heatmaps (demo_code.py parity)
# =============================================================================

class ClassNet(nn.Module):
    """Wrapper from the paper's demo: forward returns one class logit."""

    def __init__(self, model, index):
        super().__init__()
        self.model = model
        self.index = index

    def forward(self, x):
        final = self.model(x)
        return final[:, self.index]


class SelectedLogitTarget:
    """Target on the already-selected class logit of ClassNet."""

    def __init__(self, cls):
        self.cls = cls

    def __call__(self, model_output):
        return model_output.sum()


def gradcam_heatmap(model, x, cls):
    """Paper-style GradCAM at lse3.check for one class; returns HxW in [0, 1]."""
    classifier = ClassNet(model, cls)
    x = x.to(next(model.parameters()).device)
    # Layer from the heatmap generation: Identity between the per-class bias
    # shift and the log-sum-exp reduction inside the final LSE pooling.
    target_layers = [classifier.model.lse3.check]
    cam = GradCAM(model=classifier, target_layers=target_layers)
    try:
        grayscale = cam(input_tensor=x, targets=[SelectedLogitTarget(cls)])
    finally:
        cam.activations_and_grads.release()
    return grayscale[0, :].cpu().numpy() if hasattr(grayscale[0, :], 'cpu') else grayscale[0, :]


def paper_jet_heatmap(gray, size):
    """JET colormap at input resolution, as the paper's demo writes it."""
    cam8 = np.uint8(255 * gray)
    t = torch.from_numpy(cam8.astype(np.float32))[None, None]
    resized = F.interpolate(t, size=(size, size), mode='bicubic', align_corners=False)
    resized = resized.clamp(0, 255).squeeze().numpy().astype(np.uint8)
    return plt.get_cmap('jet')(resized / 255.0)[..., :3]


def visualize_gradcam(model, name, image, label_vec, probs, img_id, out_dir, img_size, label_names):
    """Per-class GradCAM panel (paper style) + raw JET heatmap PNGs like demo_code.py."""
    n_classes = len(label_names)

    fig, axes = plt.subplots(1, n_classes + 1, figsize=(4 * (n_classes + 1), 4.5))
    gt_txt = ', '.join(label_names[c] for c in range(n_classes) if label_vec[c] > 0) or 'none'
    axes[0].imshow(denormalize(image))
    axes[0].set_title(f'input (id {img_id})\ngt: {gt_txt}', fontsize=9)
    axes[0].axis('off')

    for cls in range(n_classes):
        gray = gradcam_heatmap(model, image.unsqueeze(0), cls)
        rgb_heat = paper_jet_heatmap(gray, img_size)
        # Raw heatmap file with the paper demo's naming (per-class JET map)
        raw_png = os.path.join(out_dir, f'{img_id}_{cls}_{name}.png')
        plt.imsave(raw_png, rgb_heat)

        blended = 0.5 * denormalize(image) + 0.5 * rgb_heat
        tag = ' (pred)' if cls == int(probs.argmax()) else ''
        gt = '+' if label_vec[cls] > 0 else '-'
        axes[cls + 1].imshow(np.clip(blended, 0, 1))
        axes[cls + 1].set_title(f'{label_names[cls]}{tag} | gt{gt} | p={probs[cls]:.3f}', fontsize=9)
        axes[cls + 1].axis('off')

    fig.suptitle(f'{name} pooling | GradCAM at lse3.check | image {img_id} | gt: {gt_txt}', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'{name}_gradcam_{img_id}.png'), dpi=140)
    plt.close(fig)


# =============================================================================
# Driver
# =============================================================================

def pick_images(df, label_columns, num_images, img_id_column, img_name_column):
    """Spread the sample across positive classes so rare subtypes are visible."""
    id_col = img_name_column if img_name_column is not None else img_id_column
    picks, seen = [], set()
    per_class = max(1, num_images // len(label_columns) or 1)
    for cls in label_columns:
        if cls not in df.columns:
            continue
        subset = df[df[cls] > 0]
        for _, row in subset.head(per_class).iterrows():
            key = str(row[id_col])
            if key not in seen:
                picks.append(row)
                seen.add(key)
    for _, row in df.iterrows():
        if len(picks) >= num_images:
            break
        key = str(row[id_col])
        if key not in seen:
            picks.append(row)
            seen.add(key)
    return picks[:num_images]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lse-checkpoint', required=True,
                    help='first checkpoint (best_model.pth or checkpoint.pt)')
    ap.add_argument('--checkpoint-b', default=None,
                    help='second checkpoint to compare against; the pair must share the same architecture '
                         '(e.g. consistency-on vs consistency-off, both LSE)')
    ap.add_argument('--primary-pooling', default='lse', choices=['lse', 'avg'],
                    help="pooling of the --lse-checkpoint model")
    ap.add_argument('--pooling-b', default=None, choices=['lse', 'avg'],
                    help="pooling of --checkpoint-b; defaults to --primary-pooling (same architecture)")
    ap.add_argument('--labels', default=None,
                    help='optional comma-separated display labels for the two models, '
                         'e.g. "cons-on,cons-off"; defaults to the pooling names')
    ap.add_argument('--avg-checkpoint', default=None,
                    help='shorthand for a second checkpoint with avg pooling (pooling comparison)')

    ap.add_argument('--data-dir', default='/kaggle/input/rsna-ich')
    ap.add_argument('--metadata-file', default='sample_95k.parquet',
                    help='Metadata table (parquet or csv), one row per image')
    ap.add_argument('--img-dir', default='images')
    ap.add_argument('--img-id-column', default='image_id')
    ap.add_argument('--img-name-column', default=None,
                    help='Optional column holding the full image filename')
    ap.add_argument('--img-ext', default='png')
    ap.add_argument('--label-columns', default=','.join(DEFAULT_LABEL_COLUMNS),
                    help='Comma-separated 0/1 label columns, in model output order')
    ap.add_argument('--img-size', type=int, default=512)
    ap.add_argument('--num-images', type=int, default=4)
    ap.add_argument('--ids', default=None,
                    help='Comma-separated image ids to visualize exactly (overrides auto-picking); '
                         'use the selected_images.csv manifest of a previous run to reuse its set')
    ap.add_argument('--mode', default='both', choices=['maps', 'gradcam', 'both'],
                    help='maps: per-scale evidence maps; gradcam: paper-style lse3.check GradCAM')
    ap.add_argument('--out-dir', default='explanations_ich_out')
    args = ap.parse_args()

    if args.mode in ('gradcam', 'both') and GradCAM is None:
        raise SystemExit(f'--mode {args.mode} requires pytorch-grad-cam: pip install pytorch-grad-cam ({_GRADCAM_ERROR})')

    label_names = [c.strip() for c in args.label_columns.split(',') if c.strip()]
    num_classes = len(label_names)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    df = read_metadata(os.path.join(args.data_dir, args.metadata_file))
    missing = [c for c in label_names if c not in df.columns]
    if missing:
        raise SystemExit(f'Label columns {missing} not found; available: {list(df.columns)}')

    # Pick only from images that exist on disk (partial image folders): one
    # directory listing + set lookups, mirroring the trainer's filter.
    img_root = os.path.join(args.data_dir, args.img_dir)
    id_col = args.img_name_column if args.img_name_column else args.img_id_column
    exts = (args.img_ext if args.img_ext.startswith('.') else '.' + args.img_ext,) + IMG_EXTS
    present = set(os.listdir(img_root))
    have = df[id_col].astype(str).map(lambda i: any(i + e in present for e in exts))
    if not have.all():
        print(f'WARNING: {int((~have).sum())} rows reference images missing from {img_root}; '
              f'picking from the {int(have.sum())} available')
        df = df[have].copy()

    if args.ids:
        wanted = [i.strip() for i in args.ids.split(',') if i.strip()]
        id_series = df[id_col].astype(str)
        known = set(id_series)
        missing_ids = [i for i in wanted if i not in known]
        if missing_ids:
            raise SystemExit(f'--ids not found in the (on-disk) metadata: {missing_ids[:5]}')
        picks = [df.loc[id_series[id_series == i].index[0]] for i in wanted]
    else:
        picks = pick_images(df, label_names, args.num_images, args.img_id_column, args.img_name_column)

    # Manifest so a later comparison visualizes exactly the same images.
    manifest = pd.DataFrame(picks).reset_index(drop=True)
    manifest_cols = [id_col] + [c for c in label_names if c in manifest.columns]
    manifest[manifest_cols].to_csv(os.path.join(args.out_dir, 'selected_images.csv'), index=False)
    print(f"Selected images manifest: {os.path.join(args.out_dir, 'selected_images.csv')}")
    dataset = ICHDataset(df, os.path.join(args.data_dir, args.img_dir),
                         label_columns=label_names,
                         img_id_column=args.img_id_column,
                         img_name_column=args.img_name_column,
                         img_ext=args.img_ext,
                         transform=get_transforms(args.img_size))

    models = {args.primary_pooling.upper(): load_model(args.primary_pooling, args.lse_checkpoint, device, num_classes)}
    if args.checkpoint_b and args.checkpoint_b != args.lse_checkpoint:
        pooling_b = args.pooling_b or args.primary_pooling
        label_b = pooling_b.upper()
        if args.labels:
            label_b = args.labels.split(',')[1].strip()
        models[label_b] = load_model(pooling_b, args.checkpoint_b, device, num_classes)
    elif args.avg_checkpoint and args.avg_checkpoint != args.lse_checkpoint:
        models['AVG'] = load_model('avg', args.avg_checkpoint, device, num_classes)
    if args.labels:
        label_a = args.labels.split(',')[0].strip()
        models = {(label_a if i == 0 else k): v for i, (k, v) in enumerate(models.items())}

    print(f'Visualizing {len(picks)} images across {list(models)} ({args.mode}) -> {args.out_dir}')
    for _, row in pd.DataFrame(picks).iterrows():
        img_id = str(row[args.img_name_column] if args.img_name_column else row[args.img_id_column])
        idx = int(dataset.df.index[dataset.df[args.img_name_column if args.img_name_column
                                                   else args.img_id_column].astype(str) == img_id][0])
        image, label_vec = dataset[idx]
        label_vec = label_vec.numpy()
        for mname, model in models.items():
            logits, maps = capture_maps(model, image.unsqueeze(0))
            probs = torch.sigmoid(logits)[0]  # multi-label: sigmoid, not softmax
            if args.mode in ('maps', 'both'):
                visualize_maps(model, mname, image, label_vec, probs, maps, args.out_dir, img_id, label_names)
            if args.mode in ('gradcam', 'both'):
                visualize_gradcam(model, mname, image, label_vec, probs, img_id, args.out_dir,
                                  args.img_size, label_names)
            pred_txt = ', '.join(label_names[c] for c in torch.topk(probs, k=2).indices.tolist())
            print(f'  [{mname}] saved visualizations for image {img_id} (top classes: {pred_txt})')

    print('Done.')


if __name__ == '__main__':
    main()

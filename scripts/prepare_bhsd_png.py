#!/usr/bin/env python3
"""Convert paired BHSD NIfTI volumes into the evaluator's PNG layout.

Uses the orientation, CT window, and adjacent-slice channel stacking from
Chen & Kuo's ``nii_to_png_3ch`` utility. Label IDs follow the official BHSD
dataset.json by default: 1 EDH, 2 IPH, 3 IVH, 4 SAH, 5 SDH.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def nifti_stem(path: Path) -> str:
    name = path.name
    return name[:-7] if name.lower().endswith(".nii.gz") else path.stem


def find_volumes(root: Path) -> dict[str, Path]:
    paths = [*root.rglob("*.nii"), *root.rglob("*.nii.gz")]
    return {nifti_stem(path): path for path in paths if path.is_file()}


def oriented_slice(volume: np.ndarray, index: int) -> np.ndarray:
    """Match the original repo's flip(swapaxes(volume[:,:,z]))."""
    return np.flip(np.swapaxes(volume[:, :, index], 0, 1))


def convert_volume(image_path: Path, mask_path: Path, image_out: Path,
                   mask_out: Path, window_width: float,
                   window_center: float) -> tuple[int, bool]:
    try:
        import nibabel as nib
    except ImportError as exc:
        raise SystemExit(
            "NIfTI preparation requires nibabel. In the Kaggle notebook run: pip install nibabel"
        ) from exc

    image_obj = nib.load(str(image_path))
    mask_obj = nib.load(str(mask_path))
    image_volume = np.asarray(image_obj.dataobj, dtype=np.float32)
    if image_volume.ndim != 3 or len(mask_obj.shape) != 3:
        raise ValueError(f"Expected 3D image/mask volumes: {image_path.name}, {mask_path.name}")
    mask_resampled = image_volume.shape != mask_obj.shape or not np.allclose(
        image_obj.affine, mask_obj.affine, atol=1e-4
    )
    if mask_resampled:
        # The supplied label_192 set has four masks whose NIfTI affine differs
        # from its CT affine, despite matching array shapes. Resample labels
        # onto the CT voxel grid with nearest-neighbour interpolation so each
        # generated image slice is paired with a spatially aligned mask slice.
        from nibabel.processing import resample_from_to

        mask_obj = resample_from_to(
            mask_obj,
            (image_obj.shape, image_obj.affine),
            order=0,
            mode="constant",
            cval=0.0,
        )
    mask_volume = np.asarray(mask_obj.dataobj)
    if image_volume.shape != mask_volume.shape:
        raise ValueError(
            f"Could not align image/mask voxel grids for {image_path.name}: "
            f"{image_volume.shape} vs {mask_volume.shape}"
        )
    if not np.isfinite(image_volume).all():
        raise ValueError(f"Non-finite CT values in {image_path}")
    rounded_labels = np.rint(mask_volume).astype(np.int16)
    unique_labels = np.unique(rounded_labels)
    if not np.allclose(mask_volume, rounded_labels, atol=1e-3) or not set(unique_labels).issubset(set(range(6))):
        raise ValueError(
            f"Unexpected BHSD labels in {mask_path}: {unique_labels[:16].tolist()}; "
            "expected official IDs 0..5 from dataset.json"
        )

    lower = window_center - window_width / 2.0
    upper = window_center + window_width / 2.0
    windowed = np.clip(image_volume, lower, upper)
    windowed = np.rint((windowed - lower) * (255.0 / (upper - lower))).astype(np.uint8)

    image_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)
    depth = image_volume.shape[2]
    for index in range(depth):
        previous = oriented_slice(windowed, max(index - 1, 0))
        current = oriented_slice(windowed, index)
        following = oriented_slice(windowed, min(index + 1, depth - 1))
        rgb = np.stack((previous, current, following), axis=-1)
        labels = oriented_slice(rounded_labels, index).astype(np.uint8)
        filename = f"{image_path.name[:-7] if image_path.name.lower().endswith('.nii.gz') else image_path.stem}_{index:04d}.png"
        Image.fromarray(rgb, mode="RGB").save(image_out / filename)
        Image.fromarray(labels, mode="L").save(mask_out / filename)
    return depth, mask_resampled


def resolve_input_dirs(dataset_root: Path) -> tuple[Path, Path]:
    """Find the BHSD image and `ground truths` folders in the supplied archive."""
    candidates = (dataset_root, dataset_root / "label_192")
    for candidate in candidates:
        images = candidate / "images"
        for label_name in ("ground truths", "ground_truths", "labels"):
            masks = candidate / label_name
            if images.is_dir() and masks.is_dir():
                return images, masks
    raise SystemExit(
        f"Could not find images/ and ground truths/ under {dataset_root} "
        "(also checked one nested label_192/ folder)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        help="BHSD archive root; detects images/ plus ground truths/, including nested label_192/")
    parser.add_argument("--image-dir", type=Path,
                        help="Folder with annotated BHSD CT NIfTI volumes")
    parser.add_argument("--mask-dir", type=Path,
                        help="Folder with matching BHSD label NIfTI volumes")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output root; creates images/<case>/ and labels/<case>/")
    parser.add_argument("--window-width", type=float, default=130.0)
    parser.add_argument("--window-center", type=float, default=25.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dataset_root is not None:
        if args.image_dir is not None or args.mask_dir is not None:
            raise SystemExit("Use --dataset-root or --image-dir with --mask-dir, not both")
        args.image_dir, args.mask_dir = resolve_input_dirs(args.dataset_root)
    elif args.image_dir is None or args.mask_dir is None:
        raise SystemExit("Provide --dataset-root or both --image-dir and --mask-dir")

    image_volumes = find_volumes(args.image_dir)
    mask_volumes = find_volumes(args.mask_dir)
    if not image_volumes:
        raise SystemExit(f"No .nii or .nii.gz images found under {args.image_dir}")
    if set(image_volumes) != set(mask_volumes):
        missing_masks = sorted(set(image_volumes) - set(mask_volumes))
        missing_images = sorted(set(mask_volumes) - set(image_volumes))
        raise SystemExit(
            f"NIfTI pair mismatch. Missing masks for {missing_masks[:5]}; "
            f"missing images for {missing_images[:5]}"
        )
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output directory is not empty; choose a new folder: {args.output}")

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    total_slices = 0
    for case_id in sorted(image_volumes):
        image_dir = args.output / "images" / case_id
        mask_dir = args.output / "labels" / case_id
        count, mask_resampled = convert_volume(
            image_volumes[case_id], mask_volumes[case_id], image_dir, mask_dir,
            args.window_width, args.window_center,
        )
        total_slices += count
        manifest.append({
            "case_id": case_id,
            "image_nifti": str(image_volumes[case_id].resolve()),
            "mask_nifti": str(mask_volumes[case_id].resolve()),
            "slices": count,
            "mask_resampled_to_image_grid": mask_resampled,
        })
        print(f"Prepared {case_id}: {count} paired slices")

    (args.output / "preparation_manifest.json").write_text(
        json.dumps({
            "window_width_hu": args.window_width,
            "window_center_hu": args.window_center,
            "image_dir": str(args.image_dir.resolve()),
            "mask_dir": str(args.mask_dir.resolve()),
            "slice_channels": ["previous", "middle", "next"],
            "boundary_policy": "repeat edge slice",
            "mask_alignment": "nearest-neighbour resampling to CT grid when shape or affine differs",
            "mask_id_source": "official BHSD dataset.json",
            "cases": manifest,
            "total_slices": total_slices,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared {len(manifest)} cases and {total_slices} slices in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

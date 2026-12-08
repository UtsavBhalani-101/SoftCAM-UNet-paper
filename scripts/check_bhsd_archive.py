"""Day-0 BHSD integrity check.

Checks the label_192 archive: pairing, value ranges, label values, zip
contents, and renders mask overlays on several slices for visual alignment.

Usage:
  python scripts/check_bhsd_archive.py \
      --dataset-root "D:/MICCAI paper artifacts/datasets/label_192/label_192" \
      --zip "D:/MICCAI paper artifacts/datasets/label_192.zip" \
      --out "D:/MICCAI paper artifacts/visualizations/BHSD_day0_checks"
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

LABEL_NAMES = {
    0: "background",
    1: "epidural",
    2: "intraparenchymal",
    3: "intraventricular",
    4: "subarachnoid",
    5: "subdural",
}


def check_zip(zip_path: str) -> dict:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
    images = [n for n in names if "/images/" in n and n.endswith(".nii.gz")]
    masks = [n for n in names if "/ground truths/" in n and n.endswith(".nii.gz")]
    return {
        "zip_entries": len(names),
        "zip_images": len(images),
        "zip_masks": len(masks),
        "has_both_images_and_masks": len(images) > 0 and len(masks) > 0,
    }


def overlay_slices(image: np.ndarray, mask: np.ndarray, case: str, out_dir: str, n_slices: int = 4) -> list[str]:
    lesion = mask > 0
    slice_lesion = lesion.reshape(-1, lesion.shape[-1]).sum(axis=0)
    order = np.argsort(-slice_lesion)
    chosen = sorted(set(int(s) for s in order[: max(n_slices * 3, 12)][:n_slices]))
    paths = []
    for s in chosen:
        sl_img = image[..., s]
        sl_mask = mask[..., s]
        fig, ax = plt.subplots(figsize=(5, 5))
        vmin = float(np.percentile(sl_img, 0.5))
        vmax = float(np.percentile(sl_img, 99.5))
        ax.imshow(sl_img, cmap="gray", vmin=min(vmin, vmax - 1.0), vmax=max(vmax, vmin + 1.0))
        overlay = np.zeros(sl_mask.shape + (4,))
        for lab in range(1, 6):
            m = sl_mask == lab
            if m.any():
                color = plt.cm.tab10(lab)
                overlay[m] = (*color[:3], 0.45)
        ax.imshow(overlay)
        ax.set_title(f"{case} slice {s}")
        ax.axis("off")
        p = os.path.join(out_dir, f"overlay_{case.replace('.nii.gz', '')}_s{s}.png")
        fig.savefig(p, dpi=110, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--zip", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-cases", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    img_dir = os.path.join(args.dataset_root, "images")
    gt_dir = os.path.join(args.dataset_root, "ground truths")
    imgs = sorted(os.listdir(img_dir))
    gts = sorted(os.listdir(gt_dir))

    report: dict = {
        "dataset_root": args.dataset_root,
        "n_images": len(imgs),
        "n_masks": len(gts),
        "names_match": imgs == gts,
    }
    if args.zip and os.path.exists(args.zip):
        report["zip"] = check_zip(args.zip)

    step = max(1, len(imgs) // args.n_cases)
    cases = [imgs[i] for i in range(0, len(imgs), step)][: args.n_cases]
    report["cases"] = []
    for case in cases:
        im = nib.load(os.path.join(img_dir, case))
        mk = nib.load(os.path.join(gt_dir, case))
        idata = np.asarray(im.dataobj, dtype=np.float32)
        mdata = np.rint(np.asarray(mk.dataobj)).astype(np.int16)
        labels = np.unique(mdata).tolist()
        entry = {
            "case": case,
            "image_shape": list(im.shape),
            "image_dtype": str(im.get_data_dtype()),
            "image_value_range": [float(idata.min()), float(idata.max())],
            "mask_labels": labels,
            "mask_label_names": [LABEL_NAMES.get(int(v), str(v)) for v in labels],
            "affines_match": bool(np.allclose(im.affine, mk.affine)),
            "voxel_counts": {LABEL_NAMES.get(int(v), str(v)): int((mdata == v).sum()) for v in labels},
        }
        entry["overlays"] = overlay_slices(idata, mdata, case, args.out)
        report["cases"].append(entry)
        print(case, entry["image_shape"], entry["image_value_range"], labels)

    out_json = os.path.join(args.out, "bhsd_check_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("wrote", out_json)


if __name__ == "__main__":
    main()

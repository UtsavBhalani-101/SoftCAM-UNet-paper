"""Convert RSNA DICOM slices of the Day-0 subset to 3-slice uint8 PNG inputs.

Protocol (Day-0 spec):
  - DICOM -> HU via RescaleSlope/Intercept.
  - Soft-tissue window: center 25, width 130 -> HU range [-40, 90].
  - Scale to uint8 [0, 255]. Most slices are native 512x512; off-size
    acquisitions (e.g. 768x768 scans) are resized to 512x512 bilinear and
    counted in the end-of-run summary.
  - Stack 3 consecutive slices by z-order (center slice in the middle
    channel); edge slices are repeated when the scan boundary is hit.
  - One RGB PNG per center slice: R = previous, G = center, B = next.

Resumable: existing outputs are skipped; progress is written per scan, so an
interrupted run continues where it stopped. Run the 50-scan pilot first and
read the printed GB estimate before launching the full conversion.

Usage (Kaggle, where the RSNA DICOMs are mounted):
  python scripts/convert_rsna_subset.py \
      --split-csv splits/rsna_train_scans.csv \
      --dicom-dir /kaggle/input/rsna-intracranial-hemorrhage-detection/stage_2_train \
      --out-dir /kaggle/working/rsna_png_3slice \
      --pilot-scans 50

Local dry run (no DICOMs needed): add --plan-only to print per-scan work and
the projected output size without reading DICOMs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict

import numpy as np

WINDOW_CENTER = 25.0
WINDOW_WIDTH = 130.0
HU_MIN = WINDOW_CENTER - WINDOW_WIDTH / 2.0  # -40
HU_MAX = WINDOW_CENTER + WINDOW_WIDTH / 2.0  # 90
TARGET_SIZE = (512, 512)


def load_split(path: str) -> dict[str, list[dict]]:
    scans: dict[str, list[dict]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            scans[r["series_uid"]].append(r)
    for s in scans:
        scans[s].sort(key=lambda r: int(r["z_rank"]))
    return dict(scans)


def dicom_to_uint8(ds) -> np.ndarray:
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = ds.pixel_array.astype(np.float32) * slope + intercept
    win = np.clip(hu, HU_MIN, HU_MAX)
    return np.rint((win - HU_MIN) / (HU_MAX - HU_MIN) * 255.0).astype(np.uint8)


def convert_scan(series_uid: str, slices: list[dict], dicom_dir: str,
                 out_dir: str) -> tuple[int, float, int]:
    import pydicom

    n = len(slices)
    planes: list[np.ndarray] = []
    resized = 0
    for r in slices:
        dcm_path = os.path.join(dicom_dir, f"{r['image_id']}.dcm")
        ds = pydicom.dcmread(dcm_path)
        arr = dicom_to_uint8(ds)
        if arr.shape != TARGET_SIZE:
            from PIL import Image

            arr = np.asarray(Image.fromarray(arr).resize(
                (TARGET_SIZE[1], TARGET_SIZE[0]), Image.BILINEAR))
            resized += 1
        planes.append(arr)
    if resized:
        print(f"  {series_uid}: resized {resized}/{n} slices "
              f"from non-{TARGET_SIZE[0]}x{TARGET_SIZE[1]} to "
              f"{TARGET_SIZE[0]}x{TARGET_SIZE[1]}", flush=True)

    written = 0
    bytes_written = 0
    for i, r in enumerate(slices):
        prev_i = max(i - 1, 0)
        next_i = min(i + 1, n - 1)
        rgb = np.stack([planes[prev_i], planes[i], planes[next_i]], axis=-1)
        out_path = os.path.join(out_dir, f"{r['image_id']}.png")
        if os.path.exists(out_path):
            written += 1
            bytes_written += os.path.getsize(out_path)
            continue
        try:
            import cv2

            cv2.imwrite(out_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        except ImportError:
            from PIL import Image

            Image.fromarray(rgb).save(out_path)
        written += 1
        bytes_written += os.path.getsize(out_path)
    return written, bytes_written / 1e9, resized


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--dicom-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pilot-scans", type=int, default=0,
                    help="convert only the first N scans (pilot, 0 = all)")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()

    scans = load_split(args.split_csv)
    names = sorted(scans)
    if args.pilot_scans:
        names = names[: args.pilot_scans]

    total_slices = sum(len(scans[s]) for s in names)
    print(f"scans: {len(names)}, slices: {total_slices}")
    if args.plan_only:
        plan_dir = args.out_dir or "."
        os.makedirs(plan_dir, exist_ok=True)
        json.dump({"scans": len(names), "slices": total_slices,
                   "note": "pilot first; measure GB from pilot outputs before full run"},
                  open(os.path.join(args.out_dir or ".", "convert_plan.json"), "w"), indent=2)
        return

    assert args.dicom_dir and os.path.isdir(args.dicom_dir), \
        f"DICOM dir not found: {args.dicom_dir} (run this where the RSNA DICOMs are mounted)"
    os.makedirs(args.out_dir, exist_ok=True)

    done_path = os.path.join(args.out_dir, "_done_scans.txt")
    done = set()
    if os.path.exists(done_path):
        done = set(open(done_path, encoding="utf-8").read().split())

    t0 = time.time()
    gb_total = 0.0
    n_resized = 0
    n_scans_resized = 0
    for k, s in enumerate(names):
        if s in done:
            continue
        n, gb, r = convert_scan(s, scans[s], args.dicom_dir, args.out_dir)
        gb_total += gb
        if r:
            n_resized += r
            n_scans_resized += 1
        with open(done_path, "a", encoding="utf-8") as f:
            f.write(s + "\n")
        if (k + 1) % 20 == 0 or k == len(names) - 1:
            dt = time.time() - t0
            print(f"[{k + 1}/{len(names)}] last batch {n} pngs, "
                  f"cumulative {gb_total:.2f} GB, {dt / 60:.1f} min elapsed", flush=True)
            if args.pilot_scans:
                est = gb_total / (k + 1) * len(load_split(args.split_csv))
                print(f"projected FULL-run output size: ~{est:.1f} GB", flush=True)

    if n_resized:
        print(f"summary: resized {n_resized} slices across {n_scans_resized} scans "
              f"to {TARGET_SIZE[0]}x{TARGET_SIZE[1]}", flush=True)


if __name__ == "__main__":
    main()

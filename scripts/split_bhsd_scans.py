"""Split BHSD scans into a tuning set and a test set, by scan (volume).

The BHSD label_192 archive has no official lesion-evaluation split, so we
define one: ~40 tuning scans for mask-threshold selection, the rest for
testing. Fixed seed, frozen CSVs.

Usage:
  python scripts/split_bhsd_scans.py \
      --dataset-root "D:/MICCAI paper artifacts/datasets/label_192/label_192" \
      --out-dir splits --n-tuning 40 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import os
import random


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-tuning", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    img_dir = os.path.join(args.dataset_root, "images")
    cases = sorted(f for f in os.listdir(img_dir) if f.endswith(".nii.gz"))
    if len(cases) < args.n_tuning:
        raise SystemExit(f"only {len(cases)} scans, need >= {args.n_tuning}")

    rng = random.Random(args.seed)
    shuffled = list(cases)
    rng.shuffle(shuffled)
    tuning = sorted(shuffled[: args.n_tuning])
    test = sorted(shuffled[args.n_tuning :])

    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in (("bhsd_tuning_scans.csv", tuning), ("bhsd_test_scans.csv", test)):
        path = os.path.join(args.out_dir, name)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["scan_id"])
            for case in rows:
                w.writerow([case])
        print(f"{path}: {len(rows)} scans")

    print(f"total {len(cases)} scans, seed {args.seed}, tuning {len(tuning)}, test {len(test)}")


if __name__ == "__main__":
    main()

"""Scan-grouped RSNA split from the full 95k-slice subset (sample_95k.parquet).

The subset contains 2,743 complete scans (studies). Scans whose study ID
appears in the BHSD archive (BHSD case names are RSNA patient/study pairs)
are dropped. The remainder is split by scan with a fixed seed.

The paper's counts are 2,734 train / 89 val scans; after the BHSD drop only
2,712 scans remain, so validation keeps the paper's 89 scans and train gets
the rest. This deviation is recorded in the output summary.

Usage:
  python scripts/split_rsna_scans.py \
      --parquet "D:/MICCAI paper artifacts/RSNA ICH/sample_95k.parquet" \
      --bhsd-root "D:/MICCAI paper artifacts/datasets/label_192/label_192/images" \
      --out-dir splits --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random

import pandas as pd


def bhsd_study_ids(bhsd_root: str) -> set[str]:
    ids = set()
    for f in os.listdir(bhsd_root):
        if f.endswith(".nii.gz"):
            # BHSD names are RSNA pairs: ID_<patient>_ID_<study>.nii.gz
            _, study = f[:-7].split("_ID_")
            ids.add(study)
    return ids


def write_split(path: str, scans: list[str], df: pd.DataFrame) -> tuple[int, int]:
    n_slices = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["series_uid", "study_uid", "image_id", "z_rank", "n_slices_in_scan", "z",
                    "patient", "any", "epidural", "intraparenchymal", "intraventricular",
                    "subarachnoid", "subdural", "prev", "next"])
        for s in scans:
            sl = df[df["series"] == s].sort_values("z")
            n = len(sl)
            n_slices += n
            for rank, (_, r) in enumerate(sl.iterrows()):
                w.writerow([r["series"], r["study"], r["image_id"], rank, n,
                            f"{r['z']:.4f}", r["patient"], r["any"], r["epidural"],
                            r["intraparenchymal"], r["intraventricular"], r["subarachnoid"],
                            r["subdural"], r["prev"], r["next"]])
    return len(scans), n_slices


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--bhsd-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-val", type=int, default=89)
    ap.add_argument("--n-train", type=int, default=None,
                    help="default: all remaining scans after val (paper target 2734)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(args.parquet)
    scans = df["series"].unique().tolist()
    print(f"slices: {len(df)}, scans: {len(scans)}")

    bhsd = bhsd_study_ids(args.bhsd_root)
    study_of = df.groupby("series")["study"].first()
    dropped = sorted(s for s in scans if study_of[s].removeprefix("ID_") in bhsd)
    scans = [s for s in scans if s not in set(dropped)]
    print(f"BHSD-overlapping scans dropped: {len(dropped)}; remaining: {len(scans)}")

    rng = random.Random(args.seed)
    rng.shuffle(scans)
    val = sorted(scans[: args.n_val])
    rest = sorted(scans[args.n_val :])
    train = rest if args.n_train is None else rest[: args.n_train]
    beyond = sorted(set(rest) - set(train))

    os.makedirs(args.out_dir, exist_ok=True)
    stats = {}
    for name, scan_list in (("rsna_train_scans.csv", train), ("rsna_val_scans.csv", val)):
        n_scans, n_slices = write_split(os.path.join(args.out_dir, name), scan_list, df)
        stats[name] = {"scans": n_scans, "slices": n_slices}
        print(f"{name}: {n_scans} scans, {n_slices} slices")

    extra = os.path.join(args.out_dir, "rsna_dropped_scans.csv")
    with open(extra, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["series_uid", "study_uid", "reason"])
        for s in dropped:
            w.writerow([s, study_of[s], "overlaps_bhsd"])
        for s in beyond:
            w.writerow([s, study_of[s], "beyond_train_val_targets"])
    print(f"{extra}: {len(dropped)} BHSD overlaps, {len(beyond)} beyond targets")

    summary = {
        "source_parquet": args.parquet,
        "seed": args.seed,
        "slices_total": int(len(df)),
        "scans_total": int(df["series"].nunique()),
        "scans_dropped_bhsd": len(dropped),
        "splits": stats,
        "deviation_from_paper": (
            "Paper trains on 2,734 scans / 91,844 slices and validates on 89 scans / "
            f"3,000 slices. This local full subset has {df['series'].nunique()} scans; "
            f"after dropping {len(dropped)} BHSD-overlapping scans, {len(scans)} remain, "
            "so train gets all of them minus the paper's 89 validation scans "
            f"({len(train)} train scans). Validation keeps the paper's scan count."
        ),
    }
    out_json = os.path.join(args.out_dir, "rsna_split_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("wrote", out_json)
    print(summary["deviation_from_paper"])


if __name__ == "__main__":
    main()

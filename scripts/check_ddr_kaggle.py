"""Day-0 DDR integrity check — self-contained, runs inside a Kaggle notebook.

Auto-discovers the DDR layout (grading CSVs + lesion-segmentation masks),
then performs the Day-0 checks:

  1. Grading: report the class distribution, drop the ungradable class
     (anything outside the 5 DR grades 0-4), and report what was dropped.
  2. Segmentation: find the lesion-annotated images (microaneurysms,
     hemorrhages, hard exudates, soft exudates) and their masks; report the
     count (expected: 757).
  3. Overlay several masks on their fundus images for visual alignment.
  4. Check whether DDR ships its own train/test split for the 757.
  5. Define the "any lesion" mask as the union of the four lesion types and
     report union coverage stats.

Usage (Kaggle cell):
  !python /kaggle/working/check_ddr_kaggle.py --data-root <mounted DDR root> \
      --out-dir /kaggle/working/ddr_day0_checks
or run directly as a script file added to the notebook.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------

LESION_KEYS = {
    "microaneurysm": ("MA", "microaneurysm", "micro-aneurysm"),
    "hemorrhage": ("HE", "hemorrhage", "haemorrhage"),
    "hard_exudate": ("EX", "hardexudate", "hard_exudate", "hard exudate"),
    "soft_exudate": ("SE", "softexudate", "soft_exudate", "soft exudate"),
}

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def list_image_dirs(root: str) -> list[str]:
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        if any(f.lower().endswith(IMAGE_EXT) for f in filenames[:200]):
            hits.append(dirpath)
    return hits


def lesion_type_of(name: str) -> str | None:
    """Token-based lesion detection, ordered so that 'soft'/'hard' win over
    the bare 'se'/'ex' codes and 'images' never matches 'ma'."""
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", name.lower()) if t]
    for t in tokens:
        if t.startswith("micro"):
            return "microaneurysm"
    for t in tokens:
        if t.startswith("hemor"):
            return "hemorrhage"
    for t in tokens:
        if t.startswith("soft"):
            return "soft_exudate"
        if t.startswith("hard"):
            return "hard_exudate"
    for t in tokens:
        if t == "ma":
            return "microaneurysm"
        if t == "he":
            return "hemorrhage"
        if t in ("ex", "exd"):
            return "hard_exudate"
        if t == "se":
            return "soft_exudate"
    return None


def discover(root: str) -> dict:
    """Locate grading CSVs and the four lesion mask directories."""
    report: dict = {"root": root}
    csvs = []
    mask_dirs: dict[str, list[str]] = defaultdict(list)
    image_dirs = []
    for dirpath, dirnames, filenames in os.walk(root):
        for f in filenames:
            if f.lower().endswith(".csv"):
                csvs.append(os.path.join(dirpath, f))
        for d in dirnames:
            t = lesion_type_of(d)
            # any directory whose name encodes a lesion type may hold masks
            if t and any(f.lower().endswith(IMAGE_EXT) for f in os.listdir(os.path.join(dirpath, d))[:50]):
                mask_dirs[t].append(os.path.join(dirpath, d))
    # image dirs: dirs with many images and no lesion key in their path
    for d in list_image_dirs(root):
        if not lesion_type_of(os.path.basename(d)):
            image_dirs.append(d)
    report["csv_files"] = csvs
    report["mask_dirs"] = {k: v for k, v in mask_dirs.items()}
    report["image_dirs"] = image_dirs
    return report


def image_stem(path: str) -> str:
    base = os.path.basename(path)
    return re.sub(r"\.[^.]+$", "", base)


LESION_CODES = ("microaneurysms", "microaneurysm", "hemorrhages", "hemorrhage",
                "haemorrhages", "haemorrhage", "hardexudates", "hardexudate",
                "softexudates", "softexudate", "ma", "he", "exd", "ex", "se")


def mask_image_id(path: str) -> str:
    """DDR mask files are named <image_id>[_-]?<lesion code>.png — strip the
    trailing lesion code (and its separator) while keeping the image ID's own
    separators intact."""
    stem = image_stem(path)
    changed = True
    while changed:
        changed = False
        low = stem.lower()
        for code in sorted(LESION_CODES, key=len, reverse=True):
            for sep in ("_", "-", " "):
                if low.endswith(sep + code):
                    stem = stem[: len(stem) - len(code) - len(sep)]
                    changed = True
                    break
            if changed:
                break
    return stem.strip("_- ")


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

def check_grading(csvs: list[str]) -> dict:
    """Read every CSV; identify grading tables and the class distribution.
    Ungradable = any label value outside {0,1,2,3,4}."""
    result: dict = {"tables": []}
    for path in csvs:
        try:
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                rows = list(csv.DictReader(f))
        except Exception as exc:  # noqa: BLE001
            result["tables"].append({"file": path, "error": str(exc)})
            continue
        if not rows:
            continue
        columns = list(rows[0].keys())
        # heuristics: a grading table has an id-ish column and a small-int label column
        id_col = next((c for c in columns if c.lower() in ("id", "image", "image_id", "name", "file", "filename")), columns[0])
        label_col, dist = None, None
        for c in columns:
            if c == id_col:
                continue
            values = [r[c].strip() for r in rows]
            try:
                ints = [int(float(v)) for v in values]
            except ValueError:
                continue
            uniq = sorted(set(ints))
            if 0 <= min(uniq) and max(uniq) <= 6 and len(uniq) <= 8:
                label_col = c
                dist = {str(v): ints.count(v) for v in uniq}
                break
        entry = {"file": path, "rows": len(rows), "columns": columns, "id_column": id_col}
        if label_col:
            entry.update({"label_column": label_col, "class_distribution": dist})
            bad = {k: v for k, v in dist.items() if int(k) not in (0, 1, 2, 3, 4)}
            entry["ungradable_counts"] = bad
            entry["ungradable_total"] = sum(bad.values())
            entry["rows_after_drop"] = len(rows) - entry["ungradable_total"]
        result["tables"].append(entry)
    return result


def collect_masks(mask_dirs: dict[str, list[str]]) -> dict[str, dict[str, list[str]]]:
    """lesion -> image_id -> [mask paths]"""
    masks: dict[str, dict[str, list[str]]] = {}
    for lesion, dirs in mask_dirs.items():
        per_image: dict[str, list[str]] = defaultdict(list)
        for d in dirs:
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(IMAGE_EXT):
                    per_image[mask_image_id(f)].append(os.path.join(d, f))
        masks[lesion] = dict(per_image)
    return masks


def find_image_for(image_id: str, image_dirs: list[str]) -> str | None:
    for d in image_dirs:
        candidate = os.path.join(d, image_id)
        for ext in IMAGE_EXT:
            if os.path.exists(candidate + ext):
                return candidate + ext
        # case-insensitive scan of one dir
        try:
            for f in os.listdir(d):
                if image_stem(f) == image_id and f.lower().endswith(IMAGE_EXT):
                    return os.path.join(d, f)
        except OSError:
            continue
    return None


def check_split_files(root: str, csvs: list[str], lesion_images: set[str]) -> dict:
    """Does DDR ship its own split for the lesion-annotated images?"""
    evidence = []
    for path in csvs:
        low = os.path.basename(path).lower()
        if any(k in low for k in ("train", "test", "val", "split")):
            try:
                with open(path, newline="", encoding="utf-8", errors="replace") as f:
                    ids = [next(iter(r.values())) for r in csv.DictReader(f)]
            except Exception:  # noqa: BLE001
                ids = []
            overlap = len({image_stem(i) for i in ids} & lesion_images)
            evidence.append({"file": path, "rows": len(ids), "lesion_overlap": overlap})
    # directory-based splits: dirs named train/test/val whose images match the
    # lesion-annotated set; .cache copies are skipped
    seen_dirs = set()
    for dirpath, dirnames, filenames in os.walk(root):
        if ".cache" in Path(dirpath).parts or ".cache" in dirpath:
            continue
        for d in dirnames:
            if d.lower() in ("train", "test", "validation", "val"):
                full = os.path.join(dirpath, d)
                if full in seen_dirs:
                    continue
                seen_dirs.add(full)
                stems = set()
                n_img = 0
                for sub, _, files in os.walk(full):
                    for f in files:
                        if f.lower().endswith(IMAGE_EXT):
                            n_img += 1
                            stems.add(image_stem(f))
                evidence.append({
                    "directory": full,
                    "images": n_img,
                    "lesion_overlap": len(stems & lesion_images),
                })
    return {"shipped_split_candidates": evidence,
            "has_split_for_757": any(e.get("lesion_overlap", 0) > 0 for e in evidence)}


def overlay(image_path: str, masks_by_lesion: dict[str, list[str]], out_path: str) -> None:
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    img_array = np.array(img).astype(np.float32)
    overlay = img_array.copy()
    colors = {"microaneurysm": (255, 0, 0), "hemorrhage": (0, 0, 255),
              "hard_exudate": (255, 255, 0), "soft_exudate": (0, 255, 0)}
    alpha = 0.45
    for lesion, paths in masks_by_lesion.items():
        for p in paths:
            m = np.array(Image.open(p).convert("L"))
            if m.shape[:2] != img_array.shape[:2]:
                continue
            binary = m > 0
            color = np.array(colors[lesion], dtype=np.float32)
            overlay[binary] = overlay[binary] * (1 - alpha) + color * alpha
    Image.fromarray(overlay.astype(np.uint8)).save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-overlays", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    disc = discover(args.data_root)
    grading = check_grading(disc["csv_files"])
    masks = collect_masks(disc["mask_dirs"])

    lesion_images: set[str] = set()
    for per_image in masks.values():
        lesion_images.update(per_image)
    matched = {i: find_image_for(i, disc["image_dirs"]) for i in sorted(lesion_images)}
    found = {i: p for i, p in matched.items() if p}

    split = check_split_files(args.data_root, disc["csv_files"], set(found))

    # union stats over a sample of images (full sweep would read all masks)
    sample = sorted(found)[: min(200, len(found))]
    union_pixels = []
    per_type_pixels: dict[str, int] = defaultdict(int)
    for image_id in sample:
        union = None
        for lesion, paths in masks.items():
            for p in paths.get(image_id, []):
                from PIL import Image

                m = np.array(Image.open(p).convert("L")) > 0
                union = m if union is None else (union | m)
                per_type_pixels[lesion] += int(m.sum())
        if union is not None:
            union_pixels.append(int(union.sum()))

    overlays_done = []
    # pick images carrying the most distinct lesion types
    def types_of(i: str) -> int:
        return sum(1 for per in masks.values() if per.get(i))
    for image_id in sorted(found, key=lambda i: (-types_of(i), i))[: args.n_overlays]:
        out = os.path.join(args.out_dir, f"overlay_{image_id}.png")
        try:
            overlay(found[image_id], {l: ps.get(image_id, []) for l, ps in masks.items()}, out)
            overlays_done.append(out)
        except Exception as exc:  # noqa: BLE001
            overlays_done.append(f"FAILED {image_id}: {exc}")

    summary = {
        "layout": {k: v for k, v in disc.items() if k != "csv_files"},
        "grading": grading,
        "lesion_mask_counts_per_type": {l: len(ps) for l, ps in masks.items()},
        "lesion_annotated_images": len(lesion_images),
        "lesion_images_with_fundus_found": len(found),
        "expected": 757,
        "count_matches_expectation": len(lesion_images) == 757,
        "split_check": split,
        "union_definition": "any-lesion mask = logical OR of microaneurysm, hemorrhage, hard exudate, soft exudate masks",
        "union_stats_sample": {
            "images_sampled": len(union_pixels),
            "mean_union_pixels": float(np.mean(union_pixels)) if union_pixels else None,
            "max_union_pixels": int(max(union_pixels)) if union_pixels else None,
            "pixels_per_type_sample": dict(per_type_pixels),
        },
        "overlays": overlays_done,
    }
    out_json = os.path.join(args.out_dir, "ddr_day0_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: summary[k] for k in (
        "lesion_annotated_images", "lesion_images_with_fundus_found", "expected",
        "count_matches_expectation", "split_check")}, indent=2, default=str))
    print("grading tables:", len(grading["tables"]))
    for t in grading["tables"]:
        if "class_distribution" in t:
            print(" ", os.path.basename(t["file"]), t["class_distribution"],
                  "ungradable:", t.get("ungradable_total"), "-> rows after drop:", t.get("rows_after_drop"))
    print("wrote", out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())

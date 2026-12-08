# Day 0 — setup status (no training)

Everything below was produced before any Day-1 number was computed. The
pre-registered decision rule lives in [decision_rule_ddr.md](decision_rule_ddr.md).

## Done locally

### BHSD integrity check — PASS
`scripts/check_bhsd_archive.py`; report and overlays in
`artifacts/visualizations/BHSD_day0_checks/` (local path:
`D:/MICCAI paper artifacts/visualizations/BHSD_day0_checks`).

- `label_192.zip` contains both `images/` (192) and `ground truths/` (192);
  names pair 1:1 with the extracted archive.
- Image values are HU-like: -2048 to 3071, int16. Masks use labels 0-5
  (background + epidural, intraparenchymal, intraventricular, subarachnoid,
  subdural).
- Mask overlays on the most-lesioned slices of 3 sampled volumes confirm the
  masks sit inside the brain and track the anatomy.

### BHSD tuning/test split — frozen
`scripts/split_bhsd_scans.py` → `splits/bhsd_tuning_scans.csv` (40 scans) and
`splits/bhsd_test_scans.csv` (152 scans), seed 42.

### RSNA scan-grouped split — frozen
`scripts/split_rsna_scans.py` over the full subset
(`D:/MICCAI paper artifacts/RSNA ICH/sample_95k.parquet`: 95,029 slices,
2,743 complete scans with real patient/study/series grouping and z-orders)
→ `splits/rsna_train_scans.csv`, `splits/rsna_val_scans.csv`,
`splits/rsna_dropped_scans.csv`, `splits/rsna_split_summary.json`, seed 42.
The split CSVs are committed to git; the Kaggle notebook downloads them from
the raw GitHub URLs of this branch (no Kaggle dataset upload needed).

- **31 scans dropped because they appear in BHSD** (BHSD case names are RSNA
  patient/study pairs; matched by study ID).
- Train: **2,623 scans / 90,897 slices**; validation: **89 scans / 3,068 slices**.

### Deviations from the paper (declared, not discovered later)
1. Paper: 2,734 train scans / 91,844 slices. Here: 2,623 / 90,897 — the local
   full subset has 2,743 scans, and after dropping the 31 BHSD-overlapping
   scans there are not enough to also match the paper's train count.
   Validation keeps the paper's 89 scans.
2. Paper validation: 3,000 slices; here 3,068 (89 scans, fixed seed).
3. The "full subset" is a 95k-slice whole-scan subsample of RSNA's 752,803
   slices, not the full competition set.
4. The 31 dropped scans are an extra safety step the paper protocol doesn't
   describe explicitly (it used BHSD only as test).
5. A small number of RSNA scans were acquired at 768x768 instead of 512x512.
   `convert_rsna_subset.py` bilinear-resizes these slices to 512x512 and
   prints an end-of-run summary (`resized N slices across M scans`); the
   exact count is recorded here once the full run finishes.

### Eval script (Algorithm 1) — implemented, sanity gate PASS
- Youden-index class thresholds on RSNA validation: already in
  `scripts/evaluate_bhsd_dice.py::calibrate_class_thresholds`.
- NEW mask-threshold tuning on the 0-255 grid over the BHSD tuning split:
  `--tune-mask-thresholds --mask-tuning-split-file splits/bhsd_tuning_scans.csv`.
  Pixels from class-gate-rejected slices count only as missed ground truth,
  matching evaluation; subtypes without tuning ground truth fall back to the
  paper's Table 4 threshold and say so in the report.
- Sanity tests: `scripts/sanity_test_eval.py` → **PASS**
  (GT-as-prediction Dice 1.000 on every defined class; random heatmaps
  average Dice 0.065, lesion classes <= 0.012).

## Runs that must happen on Kaggle (data is there, not local)

### RSNA conversion — pilot DONE, full run in progress
`scripts/convert_rsna_subset.py` — DICOM → HU → window C25/W130 → uint8
512x512 → 3-slice RGB stack (R=prev, G=center, B=next, edge slices repeat).
Resumable via `_done_scans.txt`. Run with GPU off (pure I/O).

**Pilot (2025, Kaggle session):** 50 scans → 1,765 slices → 0.23 GB,
projected full-run output ~11.9 GB — fits under Kaggle's 20 GB output cap.

The notebook clones this repo and pulls the split CSVs from raw GitHub
(branch `cleanup/research-repo-handoff`); the converter is run as:

```
python convert_rsna_subset.py \
  --split-csv <splits-dir>/rsna_train_scans.csv \
  --dicom-dir /kaggle/input/rsna-intracranial-hemorrhage-detection/rsna-intracranial-hemorrhage-detection/stage_2_train \
  --out-dir /kaggle/working/rsna_png_3slice_train
```

Then again for `rsna_val_scans.csv` → `rsna_png_3slice_val` (same DICOM dir;
the validation scans come from the labeled training pool, not stage_2_test).

Before saving: verify both folders hold exactly 90,897 / 3,068 PNGs, spot-
check 512x512 RGB, and eyeball one slice. Then Quick Save the output as a
Kaggle dataset — Day 1 mounts it and never converts again. If a session
dies, re-attach the saved partial output and rerun; `_done_scans.txt`
continues where it stopped.

### DDR Day-0 check — lesion check DONE, grading check pending
`scripts/check_ddr_kaggle.py` — layout-agnostic; point `--data-root` at the
dataset root.

**Status (2025, Kaggle session):**
- The Kaggle mirror `mariaherrerot/ddrdataset` carries **grading images +
  DR_grading.csv only** — no segmentation masks. It cannot serve the lesion
  task; it is the source for the grading class distribution.
- The full set including lesion masks was pulled from the Hugging Face
  rehost `chanchahh/DDR-dataset` (same DDR release, includes
  `lesion_segmentation/images/{train,val,test}` and annotations) and saved
  as the Kaggle dataset `ddr-full`.
- Lesion check **PASS**: `lesion_annotated_images: 757`,
  `lesion_images_with_fundus_found: 757` — matches expectation exactly.
- The rehost ships train/val/test image directories for the segmentation
  set, but `annotations/test` appears absent (official test masks may not
  be shipped). The directory-aware split check (commit 2cda433) reruns
  against `ddr-full` to confirm `has_split_for_757` and the per-split
  lesion overlap; result to be recorded here.

Still pending on Kaggle: run the check against the grading-only mount with
`--data-root` at the folder containing `DR_grading.csv` to record the
class distribution and the ungradable drop in this doc.

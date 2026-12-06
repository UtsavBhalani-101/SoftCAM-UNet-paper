# Dataset setup

## Paper reproduction versus APTOS transfer

The launchers in `scripts/` currently run APTOS 2019 transfer baselines. Those
are useful for the next project phase but are not, by themselves, reproduction
of either paper's evaluation protocol. The paper metrics and the APTOS results
are kept in separate sections of `reports/baseline_comparison.md`.

## SoftCAM paper datasets

The SoftCAM paper's five-class fundus experiment uses the **Kaggle Diabetic
Retinopathy Detection 2015** competition, cited as Dugas et al. (2015), not
APTOS 2019. Download the competition files from the
[Kaggle DR Detection 2015 competition](https://www.kaggle.com/c/diabetic-retinopathy-detection)
after accepting its terms. The source archive contains `trainLabels.csv` and
high-resolution JPEG fundus images (plus an unlabeled test archive). Its schema
uses `image` and `level`, unlike the current APTOS trainer's `id_code` and
`diagnosis`; the current APTOS launchers cannot consume it directly.

The paper preprocesses fundus images with circle-fit cropping and resizes them
to 512 x 512. The APTOS trainers currently resize and normalize but do not
perform that circle-fit crop. A dataset adapter, paper split files, and the
paper preprocessing must be added and validated before claiming a SoftCAM
paper reproduction. The paper's lesion localization table also uses clinician
annotations on 65 DR images; those masks are a separate input and are not
provided by the competition download.

The paper also evaluates OCT and RSNA chest X-ray datasets. Those experiments
are outside the current DR baseline launchers. Do not treat their numbers as
DR grading results.

## APTOS 2019 diabetic retinopathy

1. Download the competition files from the [APTOS 2019 Blindness Detection
   Kaggle competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection).
   Kaggle account access and acceptance of competition terms may be required.
2. Extract the archive without renaming image IDs. Both APTOS trainers read
   `train.csv` columns `id_code` and `diagnosis`, then open
   `train_images/<id_code>.png`.
3. Set `MICCAI_DATA_ROOT` to the extracted directory, or pass `--data-dir` to
   the launcher. `test.csv` and `test_images/` are part of the competition
   download but are not used for labeled validation.
4. No project-specific conversion step is currently required by the APTOS
   trainers. They resize and normalize images during training.

Expected layout:

```text
<APTOS_DATA_ROOT>/
  train.csv
  train_images/<id_code>.png
  test.csv
  test_images/<image_id>.png
```

The trainers create seeded validation splits from labeled `train.csv` (the
current implementations use an 80/20 split). A smoke run still needs a small
set of real APTOS images and labels; synthetic images are only suitable for
checking the loader and wiring, not for a research result.

## RSNA ICH auxiliary workflow

The paper's SegRDNet classification validation is on RSNA ICH. Download the
[RSNA Intracranial Hemorrhage Detection competition data](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection)
under its access terms. The separate ICH launcher expects a prepared root
containing a metadata table (default `sample_95k.parquet`) and an `images/`
directory. Metadata must have
one row per image, six binary label columns by default, and either a usable
precomputed `split` column or a patient identifier for a seeded patient-level
split. Use `MICCAI_RSNA_ICH_DATA_ROOT` or `--data-dir` to locate this root.

The paper preprocessing applies a 130 HU window width and 25 HU window center,
stacks three adjacent slices as input, and uses the middle-slice mask as the
target. Prepared `sample_95k.csv`/`.parquet` metadata and `png`/`png_full`
image folders are available on this machine under
`D:\MICCAI paper artifacts\RSNA ICH`; they are outside this repository and
must be shared separately with a fresh clone. For that local archive, pass
`--data-dir "D:\MICCAI paper artifacts\RSNA ICH"` and `--img-dir png` (or
`png_full`) to `run_unet_ich_baseline.py`. BHSD masks are not in the archive.
The upstream `create_rsna_dataset.py` has machine-specific defaults and
undefined references, so it is not a ready-to-run converter.

For the paper's heatmap localization test, obtain the **BHSD** set cited as Wu
et al. (2023), with subtype masks for 192 CT scans. The Chen and Kuo paper does
not include a direct acquisition URL; use the dataset record or authors' release
and confirm its access terms. Reproduce their test selection: 90 IPH, 40 IVH,
45 SAH, 45 SDH, and 14 EDH cases (subtype lesion volume > 3000). The current
`run_unet_ich_baseline.py` calculates classification AUROC only; it does not
run the paper's BHSD mask evaluation or emit subtype Dice. Therefore, it cannot
yet reproduce Table 2. Do not compare its current RSNA classification run with
the paper's BHSD Dice values.

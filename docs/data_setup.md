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
not include a direct acquisition URL. The [official BHSD repository](https://github.com/White65534/BHSD)
links the [NIfTI dataset release](https://huggingface.co/datasets/WuBiao/BHSD);
its `dataset.json` records the official split and label IDs. Check the dataset's
access and non-commercial terms before use or redistribution.

The downloaded folder is nested as `label_192/images/` and
`label_192/ground truths/`, with 192 `.nii.gz` CTs and 192 same-named masks.
The converter detects this layout from either the outer download folder or
the inner `label_192` folder. It requires `nibabel` (install it in the Kaggle
notebook if it is not already present):

```bash
python scripts/prepare_bhsd_png.py \
  --dataset-root /kaggle/input/bhsd \
  --output /kaggle/working/bhsd-prepared
```

On this machine, the corresponding command is:

```powershell
python scripts/prepare_bhsd_png.py `
  --dataset-root "D:\MICCAI paper artifacts\datasets\label_192" `
  --output "D:\MICCAI paper artifacts\datasets\bhsd-prepared"
```

The converter pairs files by basename, validates integer mask IDs 0..5, and
resamples a mask onto its CT's voxel grid with nearest-neighbour interpolation
if shape or NIfTI affine differs. Inspection found 192 matching pairs, all
512 x 512 with 24-60 slices, IDs 0-5, and four masks with affine differences;
per-case resampling decisions are recorded in `preparation_manifest.json`.
It applies the paper's window and slice-stack orientation and repeats the edge
slice at volume boundaries. The resulting layout is:

```text
<BHSD_ROOT>/
  images/<case_id>/<slice_name>.png  # RGB, three adjacent windowed CT slices
  labels/<case_id>/<slice_name>.png  # grayscale subtype mask, same relative path
```

The image channels follow the paper's three-slice protocol with window width
130 HU and centre 25 HU. The converter writes mask IDs using the official
`dataset.json` mapping: 0 background, 1 EDH, 2 IPH, 3 IVH, 4 SAH, 5 SDH. The
evaluator also accepts the same IDs multiplied by 51. **Mapping discrepancy:**
Chen's older `ICH_B_ALL_Dataset` loader swaps IVH and SDH (it maps 3 to SDH and
5 to IVH). The evaluator defaults to the official mapping; if evaluating masks
already converted with that older loader, pass `--mask-code-map chen_upstream`.
Verify the IDs against the mask source before calculating Dice.

`scripts/evaluate_bhsd_dice.py` evaluates a saved SegRDNet checkpoint; it does
not retrain. Its `--label-columns` default is
`epidural,intraparenchymal,intraventricular,subarachnoid,subdural,any`, the
trainer's output order (the `any` channel is last); override it only if the
checkpoint was trained with a different column order. It selects subtype image
thresholds using Youden J on the RSNA validation split, unless explicit
thresholds are supplied, and refuses to auto-calibrate a subtype with fewer
than 10 validation positives (`--allow-unstable-thresholds` overrides that
refusal). It uses the paper's Table 4 mask thresholds for the `Ours` row by
default. It writes per-class global pixel Dice, additional mean-per-case Dice,
pixel counts, the thresholds, the exact evaluated case/slice manifest, and
slice count into a separate run folder.

Pass `--test-split-file` with the official BHSD `dataset.json` (from the
[official BHSD repository](https://github.com/White65534/BHSD), which specifies
96 test and 96 train cases) so only the official test cases are scored; without
it, the evaluator scores every prepared volume, which mixes training cases into
the result. The current small RSNA validation subset has only one EDH positive,
so the evaluator will refuse its automatic EDH calibration until a larger
calibration split or explicit `--class-thresholds` are provided. The evaluator
thresholds raw `fc3` evidence maps, whereas the upstream demo generates
Grad-CAM heatmaps through `lse3.check`; any Dice from this script is an
FC3-evidence-map result, not a reproduction of the paper's heatmap protocol.
Example Kaggle invocation:

```bash
python scripts/evaluate_bhsd_dice.py \
  --checkpoint /kaggle/input/rsna-checkpoint/best_model.pth \
  --bhsd-root /kaggle/input/bhsd-prepared \
  --test-split-file /kaggle/input/bhsd-dataset-json/dataset.json \
  --calibration-data-dir /kaggle/input/rsna-ich \
  --calibration-metadata sample_95k.csv \
  --calibration-image-dir png_full \
  --output /kaggle/working/miccai-results/bhsd-dice
```

The BHSD archive is available at the path above but is not stored in Git. No
Dice evaluation has been run yet. The existing RSNA checkpoint was trained on
the available `png_full` subset and used this project's run configuration;
using it evaluates that experimental setup. State the selected checkpoint,
input protocol, and thresholds alongside any Dice result.

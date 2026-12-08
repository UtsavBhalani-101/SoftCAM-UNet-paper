# SoftCAM and SegRDNet baseline repository

Research code for MICCAI 2027 baseline validation on diabetic retinopathy:
SoftCAM and Chen & Kuo's SegRDNet are kept as separate third-party codebases.
This phase does not combine the methods or change model and loss logic.

## Layout

- `third_party/softcam/`: SoftCAM source and its APTOS trainer.
- `third_party/chen_unet/`: SegRDNet source, APTOS trainer, and separate ICH tools.
- `scripts/`: APTOS and ICH launchers.
- `configs/`: experiment configuration area.
- `src/`: project-owned shared code area.
- `results/`: training output (ignored by Git).
- `reports/`: baseline comparison report area.
- `docs/`: project notes and integration questions.

## APTOS data

Download the [APTOS 2019 Blindness Detection competition
files](https://www.kaggle.com/competitions/aptos2019-blindness-detection) and
extract them so the data root contains:

```text
<APTOS_DATA_ROOT>/
  train.csv
  train_images/
  test.csv
  test_images/
```

In Kaggle, attach the competition dataset as a notebook input and pass its path
with `--data-dir`. The launcher also accepts `MICCAI_DATA_ROOT`.
The current trainers form their validation split from the labeled `train.csv`;
the competition `test.csv` has no labels and is not used for validation metrics.

## Run the APTOS baselines

From the repository root in a Kaggle notebook with the APTOS competition data
attached:

```bash
python scripts/run_softcam_baseline.py
python scripts/run_unet_baseline.py --pooling lse --consistency off
python scripts/run_aptos_baseline.py
```

Add `--smoke` to either individual APTOS launcher or the combined launcher to
use its small-subset sanity mode. The default settings are in
`configs/softcam_aptos.yaml`, `configs/segrdnet_aptos.yaml`, and
`configs/aptos_combined.yaml`; pass `--config <path>` to select another config.
Explicit command-line options override config values.

Each runner accepts `--data-dir` and `--output`. By default, each run gets a
timestamped folder under `results/` containing `config.json`, `metrics.json`,
`logs/train.md`, and `figures/`. Trainer-owned checkpoints, TensorBoard files,
and CSV summaries may also appear at the run root. The combined runner puts
the two per-model folders and a group summary in one timestamped folder. See
`docs/run_artifacts.md` for the schema and metric meanings.

The launchers currently retain the project-specific baseline settings: SoftCAM
uses its APTOS trainer without activation-map L1/L2 regularization; SegRDNet
uses deep supervision with consistency off by default. These are not claims
that the paper's full reported protocols or metrics have been reproduced.

## RSNA ICH workflow

This is a separate experiment, not an APTOS grading baseline. Set
`MICCAI_RSNA_ICH_DATA_ROOT` or pass `--data-dir`, then run
`python scripts/run_unet_ich_baseline.py`. Its metadata and image layout are
specific to the local RSNA preparation and must be supplied explicitly.
See `docs/data_setup.md` for the expected files and preprocessing caveat.

## Kaggle notebook environment

Kaggle notebooks are the project's execution and verification environment.
Attach the APTOS competition data as a notebook input and use the Kaggle GPU
runtime for training. The root `requirements.txt` pins PyTorch 2.0.0 with
CUDA 11.8; that manifest has not been validated against the current Kaggle
runtime. The previous archived runs used Kaggle's preinstalled environment.
The original SoftCAM requirements remain in
`third_party/softcam/requirements.txt`.

## Results and research status

The comparison report contains paper-reported values transcribed from the
provided paper PDFs. It keeps paper protocol results separate from APTOS
validation runs: SoftCAM's paper uses the 2015 Kaggle DR dataset, while Chen
and Kuo report AUROC on RSNA ICH and Dice on BHSD. The current APTOS launchers
cannot be compared directly to those paper protocols. Matching reproduction
fields remain blank. See `docs/data_setup.md` for data and preprocessing gaps.

BHSD Dice is a post-training evaluation. Convert the paired BHSD NIfTI images
and masks with `scripts/prepare_bhsd_png.py`, then run
`scripts/evaluate_bhsd_dice.py` with the trained SegRDNet checkpoint. This
produces a separate run folder with per-subtype Dice and pixel counts; it does
not retrain the model. The BHSD archive is stored outside this checkout and
has not yet been prepared or evaluated. See `docs/data_setup.md` for its
layout, label IDs, and commands.

The APTOS trainers currently expose classification metrics; top-k localization
and faithfulness still need evaluation code and annotations. BHSD subtype Dice
has a separate evaluator; the available BHSD masks still need preprocessing
and evaluation.
`reports/prior_aptos_runs.json` contains a summary of two runs from
the external artifacts folder. Their full logs remain outside this repository,
so a fresh clone can see the recorded values but not inspect the full logs
unless that archive is shared separately.

After runs, build the comparison table with:

```bash
python scripts/build_baseline_report.py
```

The editable paper inputs are in `reports/paper_metrics.json`; every reported
value includes its dataset, protocol, source, and table. Reproduction values
are read from `results/**/metrics.json` only when `comparison_task` matches the
paper task. The report flags a gap against seed variance only when at least two
distinct seeds provide that same metric.

See `docs/EXPERIMENTAL_CONTEXT.md` for the project motivation, completed run
results, comparisons, and future directions. See `docs/verification_status.md`
for current verification status; BHSD preparation and Dice evaluation remain
pending.

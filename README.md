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
- `results/`: local run output (ignored by Git).
- `reports/`: baseline comparison report area.
- `docs/`: project notes and integration questions.

## APTOS data

Download the APTOS 2019 Blindness Detection competition files from Kaggle and
extract them so the data root contains:

```text
<APTOS_DATA_ROOT>/
  train.csv
  train_images/
  test.csv
  test_images/
```

Point `MICCAI_DATA_ROOT` at that directory or supply `--data-dir` to a runner.
The current trainers form their validation split from the labeled `train.csv`;
the competition `test.csv` has no labels and is not used for validation metrics.

PowerShell:

```powershell
$env:MICCAI_DATA_ROOT = 'D:\data\aptos'
```

Bash:

```bash
export MICCAI_DATA_ROOT=/data/aptos
```

## Run the APTOS baselines

From the repository root, with the required Python environment active:

```bash
python scripts/run_softcam_baseline.py
python scripts/run_unet_baseline.py --pooling lse --consistency off
python scripts/run_aptos_baseline.py
```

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

## Environment

Python 3.10 is the intended interpreter. Install the CPU build for local setup
checks:

```bash
python -m pip install -r requirements-cpu.txt
```

For CUDA 11.8, use `python -m pip install -r requirements.txt`. Both manifests
use shared pins in `requirements-common.txt`. These pins have not yet been
installed or validated in a fresh environment; do not treat them as tested
until verification is complete. The original SoftCAM requirements remain in
`third_party/softcam/requirements.txt`.

## Results and research status

No paper metric is filled in by this README. Result tables must use values from
actual runs or traceable existing logs, and leave unrun values blank. APTOS
trainers currently expose classification metrics; requested explanation
faithfulness and top-k metrics need explicit evaluation code and data. See
`docs/` for follow-up protocol and integration notes.

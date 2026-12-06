# Verification status

## Verified in this workspace

- Python byte-compilation of the project launchers and active APTOS/ICH
  trainers passed.
- The `--help` entry points for all three APTOS launchers return successfully.
- `python scripts/build_baseline_report.py` generates the comparison report.
- The provided SoftCAM and Chen & Kuo paper PDFs were text-extracted and the
  reported tables were visually checked in rendered page images. Their table
  values are recorded in `reports/paper_metrics.json`.
- Existing APTOS validation logs were found in the external artifacts folder:
  `logs/baseline_softcam.md` ends with QWK 0.9188, accuracy 0.8431, macro AUC
  0.9545; `logs/baseline_unet.md` ends with QWK 0.9321, accuracy 0.8622, macro
  AUC 0.9554. They are transcribed in `reports/prior_aptos_runs.json` and are
  not paper-test reproductions.
- Prior RSNA ICH classification logs are also in the external archive. They
  record macro AUROC runs but do not contain BHSD subtype Dice, so they are not
  used as a reproduction of Chen & Kuo's Table 2.
- The external archive also contains prepared RSNA ICH metadata and PNG image
  folders under `RSNA ICH/`; these are outside Git. No APTOS training dataset
  was found or configured.

## Checks completed on the current interpreter

- `python scripts/run_softcam_baseline.py --help`: passed.
- `python scripts/run_unet_baseline.py --help`: passed.
- `python scripts/run_aptos_baseline.py --help`: passed.
- `python scripts/build_baseline_report.py`: passed and wrote the report.
- `python -m train_scripts.visualize_explanations --help` from
  `third_party/chen_unet`: passed; it emits upstream timm registry warnings.
- Starting the SoftCAM trainer with `python -m train_aptos --help` fails before
  argument parsing because this interpreter lacks `tensorboard`.
- No local model training was performed. Kaggle notebooks are the intended
  execution and verification environment.

## Not verified or not implemented

- No Kaggle smoke run was performed against the current launcher changes.
  Attach APTOS as a Kaggle notebook input and run the documented launchers with
  `--smoke`; inspect the generated config, metrics, logs, checkpoints, and
  figures. Prior archived Kaggle runs predate this refactor and do not verify
  these artifact-writing changes.
- The root CUDA 11.8/PyTorch 2.0.0 manifest has not been validated against the
  current Kaggle runtime. The earlier runs used Kaggle's preinstalled
  environment; a new local environment is not part of this project's workflow.
- The APTOS smoke option invokes the trainers' existing smoke mode (up to 200
  training images and two epochs). No end-to-end training smoke run has been
  performed.
- The paper SoftCAM fundus run uses the Kaggle DR Detection 2015 dataset and
  circle-fit cropping. Current launchers target APTOS 2019 and do not implement
  that preprocessing or the paper's patient-separated test protocol.
- The Chen & Kuo ICH classifier launcher emits classification AUROC only. The
  paper's BHSD test-mask preprocessing/evaluation and subtype Dice output are
  not implemented. BHSD masks were not found in the external artifacts list.
- The current APTOS `metrics.json` serializer does not parse Cohen's kappa
  separately or per-subtype AUROC/Dice from trainer output. Explanation metrics
  (top-k, AUDC faithfulness) also need evaluation code and annotations.
- The current changes are uncommitted, so they cannot yet be cloned into a
  Kaggle notebook for branch-level verification.

## To complete paper-level reproduction

Obtain the Kaggle DR Detection 2015 images and labels, its paper split
information and clinician annotations; implement and validate the stated
circle-fit preprocessing. For Chen & Kuo, prepare RSNA ICH using the paper's
window and slice-stack rules and obtain the cited BHSD CT/mask release. Then
add paper-task metrics to the run artifacts and run each matching protocol.
The report deliberately leaves the corresponding reproduced and delta cells
blank until those steps are complete.

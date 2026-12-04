# Cleanup baseline checkpoint

This inventory records the repository state before any restructure. It is a
planning checkpoint, not a statement that the baselines have been reproduced.

## Git state at checkpoint

- Starting branch: `main`
- Starting commit: `375a0b3` (`Filter missing images before selecting ICH explanations`)
- Working tree was clean before this file was added.
- `.gitignore` was tracked and had no uncommitted changes; its last recorded
  change was commit `2f8181b` (`Add SegRDNet RSNA ICH baseline training and explanations`).
- The approved cleanup should use a separate branch before any file moves.

## Current source layout

- `run_aptos_baseline.py`: runs the SoftCAM and SegRDNet APTOS trainers in sequence.
- `run_softcam_baseline.py`: launches the SoftCAM APTOS trainer.
- `run_unet_baseline.py`: launches the SegRDNet APTOS trainer.
- `run_unet_ich_baseline.py`: separate SegRDNet RSNA ICH workflow.
- `softcam repo/SoftCAM/`: SoftCAM source, configs, generic trainer, and APTOS trainer.
- `unet repo/Beyond-Classification-Elaborating-Network-Predictions-for-Better-Weakly-Supervised-Quantization/`:
  Chen & Kuo model, APTOS and ICH training scripts, demos, and utilities.
- `README.md`: current project overview and Kaggle-oriented instructions.
- Only SoftCAM has a repository requirements file; no shared or UNet-specific
  environment file was found.

Neither vendored source folder has a nested `.git` directory. Both contain a
top-level package named `utils`; their current training launchers run in
separate subprocesses with repository-specific working directories.

## Pre-restructure observations

- APTOS launchers and trainers default to Kaggle paths, though the launchers
  expose data and output arguments.
- SoftCAM's generic YAML config is separate from its APTOS trainer and includes
  placeholder dataset roots. Both APTOS trainers add paths to `sys.path`.
- The APTOS launcher summaries extract validation QWK. They do not currently
  produce the full requested paper-metric comparison or a common `metrics.json`.
- Existing local artifacts have been moved elsewhere by the user and are out
  of scope for this cleanup checkpoint.
- License-file changes are deferred by the user for now.

## Proposed organization after this checkpoint

- `third_party/softcam/` and `third_party/chen_unet/`: keep upstream codebases
  separate for attribution and diffability.
- `configs/`: portable experiment settings without machine-specific paths.
- `src/`: project-owned data, evaluation, explanation metrics, and result code.
- `scripts/`: one documented launcher per baseline and report generation.
- `results/`: gitignored per-run configs, metrics, logs, and figures.
- `reports/`: reproduced versus paper-reported tables, leaving unrun cells blank.
- `docs/`: dataset setup and open integration questions.
- `archive/`: retained project material that is not part of the active baseline path.

No model, loss, or training logic is changed by this inventory.

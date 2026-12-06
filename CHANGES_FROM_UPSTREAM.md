# Changes from upstream code

This list records portability and launch integration changes only. No model,
loss, or training objective was changed as part of the repository cleanup.

- SoftCAM APTOS: removed its redundant `sys.path` append; Python module
  execution from the SoftCAM directory resolves the existing `modules` package.
- SoftCAM APTOS: replaced the Kaggle data default with `MICCAI_DATA_ROOT` and
  a relative output default. The project launcher passes explicit resolved
  data and output paths.
- SegRDNet APTOS and ICH: removed the repository-root `sys.path` append and
  added a `train_scripts` package marker. Launchers execute these modules from
  the vendored repository root, including distributed launches.
- SegRDNet APTOS and ICH: replaced Kaggle data/output defaults with environment
  variables and relative output defaults; project launchers pass resolved paths.
- Project launchers were moved into `scripts/` and updated to locate vendored
  code under `third_party/`.
- Added a project-level `train_scripts` package marker for module-based
  SegRDNet training imports.
- Output paths now point to project run folders; launchers write config and
  metric JSON files and move SoftCAM heatmaps under `figures/`. The trainers'
  save-path helpers now use the caller-provided run directory directly.
- The SegRDNet APTOS launchers now invoke the vendored evidence-map visualizer
  after a successful training run and save four sample visualizations under
  `figures/`; its command output is stored in `logs/figures.md`. The visualizer
  no longer appends the vendored root to `sys.path`; module execution resolves
  its existing `models` package from the repository root. This is an inference
  and import-path change only; it does not alter model or loss behavior.
- Added a CUDA 11.8 dependency manifest with shared candidate pins. It has not
  been installed or tested; the upstream SoftCAM lock file itself was not
  modified.

These path/import changes have not yet been validated by training runs. They
should be checked in the later smoke-verification step.

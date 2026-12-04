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

These path/import changes have not yet been validated by training runs. They
should be checked in the later smoke-verification step.

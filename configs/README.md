# Experiment configuration

`softcam_aptos.yaml`, `segrdnet_aptos.yaml`, and `aptos_combined.yaml` hold the
launcher defaults. Pass another file with `--config`; explicit CLI options
override YAML values. Dataset roots are supplied with `MICCAI_DATA_ROOT` or
`--data-dir`; generated run outputs default to `results/`.

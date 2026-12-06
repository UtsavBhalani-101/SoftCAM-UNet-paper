# Run artifact layout

Each APTOS run creates `results/<model>_<timestamp>/` (or a caller-provided
output root) with:

- `config.json`: arguments and dataset location passed to the run.
- `metrics.json`: parsed final validation QWK, accuracy, macro AUC, best QWK,
  and exit status. Values remain `null` when absent from trainer output;
  `paper_reported` starts empty.
- `logs/train.md`: timestamp, command, and complete combined stdout/stderr.
- `figures/`: SoftCAM heatmaps are moved here after training; the SegRDNet
  launcher runs the author's evidence-map visualizer on four labeled samples
  after a successful training run. Its visualization command is also recorded
  in `logs/figures.md`.
- Trainer-owned checkpoints, TensorBoard event files, and CSV summaries may
  also be written at the run root.

The combined APTOS launcher creates a timestamped group folder containing one
such directory for each model and a group summary. Metrics parsed from the
`FINAL` trainer line describe the trainer's final validation evaluation; they
are not test-set results. Faithfulness and top-k precision are not currently
emitted by either APTOS trainer and therefore are not populated here.

## Kaggle environment status

Kaggle notebooks are the execution target. `requirements.txt` selects PyTorch
2.0.0 with CUDA 11.8 and shared pins from `requirements-common.txt`; this
manifest has not been validated against the current Kaggle runtime. Previous
archived runs used the Kaggle-provided environment.

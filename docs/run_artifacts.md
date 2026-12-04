# Run artifact layout

Each APTOS run creates `results/<model>_<timestamp>/` (or a caller-provided
output root) with:

- `config.json`: arguments and dataset location passed to the run.
- `metrics.json`: parsed final validation QWK, accuracy, macro AUC, best QWK,
  and exit status. Values remain `null` when absent from trainer output;
  `paper_reported` starts empty.
- `logs/train.md`: timestamp, command, and complete combined stdout/stderr.
- `figures/`: generated SoftCAM heatmaps are moved here after training. The
  current SegRDNet APTOS trainer does not generate figures, so its directory
  remains empty unless a separate explanation command is run.
- Trainer-owned checkpoints, TensorBoard event files, and CSV summaries may
  also be written at the run root.

The combined APTOS launcher creates a timestamped group folder containing one
such directory for each model and a group summary. Metrics parsed from the
`FINAL` trainer line describe the trainer's final validation evaluation; they
are not test-set results. Faithfulness and top-k precision are not currently
emitted by either APTOS trainer and therefore are not populated here.

## Environment status

`requirements.txt` selects CUDA 11.8 wheels; `requirements-cpu.txt` selects
CPU wheels. Both share pinned dependencies in `requirements-common.txt`.
These are candidate pins based on current repository imports and the SoftCAM
PyTorch versions. They have not been installed or smoke-tested; record that
verification separately before calling the environment tested.

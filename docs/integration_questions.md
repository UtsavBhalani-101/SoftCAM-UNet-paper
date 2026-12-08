# Integration questions for the next phase

This phase keeps SoftCAM and SegRDNet as separate baselines. The questions
below are recorded for a later integration design; no combined model is
implemented here.

## Pooling choice

- Chen and Kuo's paper uses log-sum-exp (LSE) pooling with scale `r = 3` for
  weakly supervised localization. The APTOS SegRDNet launcher exposes `lse` and
  `avg`; its standalone config defaults to LSE while the combined APTOS runner
  retains the earlier average-pooling setting.
- Decide whether pooling is fixed by the paper reproduction or varied as an
  explicit APTOS ablation. Do not compare the two settings as if they were the
  same protocol.
- Record spatial pooling, feature-map resolution, and scale in every run's
  config artifact.

## HLoss and ElasticNet

- The Chen & Kuo APTOS baseline leaves the SoftCAM decoder-0 head disabled and
  does not add its multi-scale consistency loss to the optimized loss.
- The SoftCAM APTOS baseline trains with cross-entropy and leaves evidence-map
  L1/L2 regularization disabled.
- The proposed HLoss-plus-ElasticNet combination is new project work. Keep a
  paper-faithful Chen baseline, a paper-faithful SoftCAM baseline, then add the
  combined objective as a separate experiment with explicit coefficients and
  loss decomposition in `metrics.json`/logs.
- Before choosing coefficients, check the scale and normalization of each
  loss term, whether the evidence tensors refer to the same decoder stages,
  whether the regularizer sees signed or positive-only maps, and whether the
  consistency target is detached. Resolve those points from source and
  controlled ablations rather than assuming equivalence from similar names.

## Evaluation and evidence

- APTOS has image-level grade labels but no lesion masks in the competition
  package. Top-k localization precision requires expert masks; faithfulness
  requires the paper's patch-occlusion protocol. Neither should be inferred
  from visually attractive heatmaps.
- Chen & Kuo's Dice endpoint requires BHSD subtype masks and the paper's
  heatmap thresholds. The post-training evaluator is in
  `scripts/evaluate_bhsd_dice.py`; it is not part of the ICH classification
  trainer. Verify mask label IDs because the official `dataset.json` and the
  older Chen loader swap IVH/SDH IDs.
- Report task, dataset split, seed, pooling, coefficients, and checkpoint
  selection rule alongside every metric. Keep paper test metrics separate
  from APTOS validation metrics.

## Attribution boundary

- The encoder-decoder architecture, APTOS trainers, original HLoss, and
  SoftCAM evidence-map design come from the vendored author code.
- A future layer that injects SoftCAM evidence into decoder stages, combines
  HLoss with ElasticNet, or adds a new evidence-state evaluation is project
  work and should be documented as such in `CHANGES_FROM_UPSTREAM.md`.

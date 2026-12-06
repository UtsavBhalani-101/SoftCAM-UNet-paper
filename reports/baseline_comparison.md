# Baseline comparison

Paper-protocol results are compared only with run artifacts whose `comparison_task` matches the paper task.
This prevents APTOS validation values from being compared directly with paper test or BHSD results.
The seed variance flag is shown only with at least two distinct seeds.

## Paper-protocol reproduction

| Model | Task | Metric | Paper | Reproduced mean ± SD | Delta | Gap flag | Paper source |
|---|---|---|---:|---:|---:|---|---|
| SoftCAM | softcam_kaggle2015_dr_multiclass_test | accuracy | 0.8510 |  |  |  | [https://proceedings.mlr.press/v315/djoumessi26a.html](https://proceedings.mlr.press/v315/djoumessi26a.html) |
| SoftCAM | softcam_kaggle2015_dr_multiclass_test | macro_auc |  |  |  |  | [https://proceedings.mlr.press/v315/djoumessi26a.html](https://proceedings.mlr.press/v315/djoumessi26a.html) |
| SoftCAM | softcam_kaggle2015_dr_multiclass_test | kappa | 0.8110 |  |  |  | [https://proceedings.mlr.press/v315/djoumessi26a.html](https://proceedings.mlr.press/v315/djoumessi26a.html) |
| SoftCAM | softcam_kaggle2015_dr_multiclass_test | top_k_precision | 0.3900 |  |  |  | [https://proceedings.mlr.press/v315/djoumessi26a.html](https://proceedings.mlr.press/v315/djoumessi26a.html) |
| SoftCAM | softcam_kaggle2015_dr_multiclass_test | faithfulness_audc | 0.6900 |  |  |  | [https://proceedings.mlr.press/v315/djoumessi26a.html](https://proceedings.mlr.press/v315/djoumessi26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | auroc/iph | 0.9730 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | auroc/ivh | 0.9980 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | auroc/sah | 0.9590 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | auroc/sdh | 0.9340 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | auroc/edh | 0.9690 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | auroc/average | 0.9670 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | dice/normal | 0.9970 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | dice/iph | 0.5510 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | dice/ivh | 0.3870 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | dice/sah | 0.2250 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | dice/sdh | 0.2450 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | dice/edh | 0.3560 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |
| SegRDNet | chen_ich_validation_bhsd_test | dice/average | 0.4600 |  |  |  | [https://proceedings.mlr.press/v315/chen26a.html](https://proceedings.mlr.press/v315/chen26a.html) |

Null paper fields mean the paper does not report that metric for the stated task. See task notes in `paper_metrics.json`.

## APTOS validation runs

These validation results use the repository's seeded 80/20 split. They are listed separately from paper test-set results.
Prior values are transcribed from existing logs in the configured artifacts directory; their full source logs remain outside this repository.

| Model | Run group | Metric | Value | Seed | Source |
|---|---|---|---:|---:|---|
| SoftCAM | prior APTOS validation | qwk | 0.9188 | 42 | D:\MICCAI paper artifacts\logs\baseline_softcam.md |
| SoftCAM | prior APTOS validation | accuracy | 0.8431 | 42 | D:\MICCAI paper artifacts\logs\baseline_softcam.md |
| SoftCAM | prior APTOS validation | macro_auc | 0.9545 | 42 | D:\MICCAI paper artifacts\logs\baseline_softcam.md |
| SegRDNet | prior APTOS validation | qwk | 0.9321 | 42 | D:\MICCAI paper artifacts\logs\baseline_unet.md |
| SegRDNet | prior APTOS validation | accuracy | 0.8622 | 42 | D:\MICCAI paper artifacts\logs\baseline_unet.md |
| SegRDNet | prior APTOS validation | macro_auc | 0.9554 | 42 | D:\MICCAI paper artifacts\logs\baseline_unet.md |

Run artifacts scanned: `results`.

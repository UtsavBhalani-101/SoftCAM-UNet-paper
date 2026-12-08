# Experimental context and handoff

This note records the project motivation, experiments completed, current
results, interpretation limits, and the proposed next experiments. It is an
experimental handoff for Kerol and future collaborators. Update it when a new
run completes or an architecture decision is made. Snapshot date: 2026-12-07.

## Project motivation

Kerol has an existing paper, [SoftCAM](https://proceedings.mlr.press/v315/djoumessi26a.html),
whose class evidence maps are connected to the model's predictions. The
project started because Kerol wanted to increase the spatial resolution of
those explanations. [Chen and Kuo's SegRDNet paper](https://proceedings.mlr.press/v315/chen26a.html)
provides a U-Net style decoder that creates higher resolution class maps. The
research question is whether that decoder can improve the resolution and
usefulness of SoftCAM evidence for diabetic retinopathy (DR) grading.

The objective is not to make maps look sharper by themselves. Evidence maps
should remain tied to the grade prediction, and their usefulness should be
measured with localization and faithfulness evidence where annotations allow.
Higher map resolution alone does not establish that a map is a faithful reason
for a prediction.

The current phase establishes the two baselines and data workflows before a
combined model is treated as a result. The local APTOS results are transfer
experiments on APTOS 2019. They are not reproductions of SoftCAM's Kaggle DR
Detection 2015 test protocol or Chen and Kuo's ICH experiments.

The initial sequence was to validate each baseline, run both on APTOS, and
only then merge their methods. Current APTOS and RSNA results are project
baseline results for the recorded data and settings. The papers' reported
numbers remain reference points when the datasets or protocols differ.

## Proposed model directions

### Approach A: SegRDNet as the base

Keep Chen and Kuo's RDNet encoder and U-Net decoder. Replace the 1x1
classification convolution at one or more decoder stages with SoftCAM's
class evidence layer. Compare a one stage model with an all four stage model.
The one stage experiment tests whether an evidence layer can be introduced
without changing the full decoder. The four stage experiment tests whether
class evidence at every scale improves the result.

The repository contains a preliminary SoftCAM head hook for SegRDNet Decoder 0
with modes `a`, `b`, and `c`. It supports a one stage experiment and is not the
requested all four stage implementation. The recorded full APTOS SegRDNet run
had this hook disabled. No combined model result is recorded here.

The hook modes are code level options within Approach A: `a` adds a SoftCAM
head, `b` keeps the original feature path and refines an evidence branch, and
`c` replaces Decoder 0 and returns features for Decoder 1. These mode letters
do not mean the high level Approach A and Approach B described above. The
hook's exact provenance should be checked against the Chen and Kuo snapshot;
the cleanup notes document portability work, not this earlier experiment.

### Approach B: SoftCAM as the base

Keep SoftCAM's backbone and prediction path. Add evidence heads to several
backbone stages, upsample their maps to a shared resolution, and sum or fuse
them into higher resolution class evidence. The evidence should still affect
the classifier output. This is the user's recommended direction for the
research project; Approach A has received most of the implementation and
baseline attention so far. Approach B has not been implemented or evaluated.

### Decisions the combined experiments still need

- Define how each scale's evidence map contributes to the class logits and
  how maps are resized, normalized, and combined.
- Compare the unchanged baseline, Approach A at one stage, Approach A at all
  four stages, and Approach B with the same data split and training settings.
- Treat pooling (`LSE` or average) as an explicit setting. The Chen and Kuo
  weakly supervised setup uses LSE with scale `r = 3`; the current DR baseline
  has one LSE run.
- Evaluate the proposed HLoss plus ElasticNet objective as separate ablations.
  Record each term and coefficient. Check map sign and scale, gradient flow,
  and whether consistency targets are detached before selecting coefficients.
- Check that prediction changes when evidence is removed or corrected. A
  localization head that does not affect the grade does not establish a
  prediction linked explanation.

## Experiments and recorded results

### APTOS 2019 DR transfer runs

The full APTOS runs used seed 42, 20 epochs, 512 pixel images, and the same
seeded 80/20 split (2,929 training images and 733 validation images). The
metrics are validation metrics. Each run is a single seed.

| Model and run | QWK | Accuracy | Macro AUC | Relevant settings |
|---|---:|---:|---:|---|
| SoftCAM, current full run | 0.9207 | 0.8486 | 0.9557 | ResNet 50; vanilla SoftCAM; map regularization disabled |
| SegRDNet, current full run | 0.9326 final; 0.9328 best at epoch 18 | 0.8636 | 0.9516 | RDNet Tiny; LSE pooling; consistency off; Decoder 0 SoftCAM hook off |
| SoftCAM, archived run (2026-11-24) | 0.9188 | 0.8431 | 0.9545 | 20 epoch run, seed 42; source log outside the repository |
| SegRDNet, archived run (2026-11-24) | 0.9321 | 0.8622 | 0.9554 | 20 epoch run, seed 42; Decoder 0 hook off; source log outside the repository |

Within the current APTOS pair, SegRDNet is higher by 0.0119 QWK and 0.0150
accuracy. SoftCAM is higher by 0.0041 macro AUC. These are descriptive
differences from one seed, not a seed variance estimate. The archived runs
provide historical context; their exact code snapshot and split files have
not been compared against the current runs.

The current smoke runs used a 200 image training cap and two epochs. SoftCAM
recorded QWK 0.7945, accuracy 0.7367, and macro AUC 0.8424. SegRDNet recorded
QWK 0.0000, accuracy 0.4884, and macro AUC 0.6942. These are setup checks, not
performance results. Both full APTOS runs saved checkpoints, metrics, logs,
and example heatmaps under `results/miccai-results/full/`.

Run records:

- [SoftCAM APTOS summary](../results/miccai-results/full/softcam/softcam_20261206-122824-022968/baseline_summary.md)
- [SoftCAM APTOS metrics](../results/miccai-results/full/softcam/softcam_20261206-122824-022968/metrics.json)
- [SegRDNet APTOS summary](../results/miccai-results/full/segrdnet/segrdnet_20261206-153058-674784/baseline_summary.md)
- [SegRDNet APTOS metrics](../results/miccai-results/full/segrdnet/segrdnet_20261206-153058-674784/metrics.json)

### Paper comparison context

SoftCAM's reported Kaggle DR Detection 2015 results in the paper record are
accuracy 0.851 and quadratic kappa 0.811. The paper reports top 30 localization
precision 0.390 and faithfulness AUDC 0.690. It does not report macro AUC in
the recorded table. APTOS 2019 validation results above use a different
dataset and split, so their numerical proximity does not establish a paper
reproduction. The report keeps these task records separate.

### RSNA ICH classification run

The current full SegRDNet ICH run used seed 42, 10 epochs, LSE pooling, and
consistency loss on. It used the precomputed split and `png_full` inputs. The
PNG archive did not contain all images referenced by the metadata: the log
records 79,049 of 85,527 training rows and 8,741 of 9,502 validation rows
dropped for missing images, leaving 6,478 training and 761 validation images.
The run completed on two Tesla T4 GPUs.

| Validation measure | Local run |
|---|---:|
| Five subtype mean AUROC, computed from logged per class values | 0.9238 |
| Six label macro AUROC reported by trainer, including `any` | 0.9255 final; 0.9256 best at epoch 9 |
| Macro F1 | 0.3937 |
| Label accuracy | 0.9049 |
| Sample accuracy | 0.7661 |

| ICH subtype | Paper AUROC | Local AUROC | Local minus paper |
|---|---:|---:|---:|
| Intraparenchymal (IPH) | 0.973 | 0.957 | -0.016 |
| Intraventricular (IVH) | 0.998 | 0.946 | -0.052 |
| Subarachnoid (SAH) | 0.959 | 0.907 | -0.052 |
| Subdural (SDH) | 0.934 | 0.862 | -0.072 |
| Epidural (EDH) | 0.969 | 0.947 | -0.022 |
| Mean of the five subtypes | 0.967 | 0.9238 | -0.0432 |

The paper reports five subtype AUROCs, while the trainer's macro includes the
additional `any` label. The five subtype mean above is calculated from the
five logged class values to make the table's label set explicit. The local run
used a much smaller available image subset than the metadata names, so these
differences describe the current experiment and do not indicate a failed
reproduction.

The ICH smoke run used a two epoch smoke configuration and recorded macro
AUROC 0.5806. Treat it as a wiring check. Full and smoke logs are in
`results2/miccai-results/rsna-ich/`. The [full ICH run summary](../results2/miccai-results/rsna-ich/full/segrdnet_ich_baseline_raw_logs/20261206-095855-210256/baseline_summary.md)
and [raw training log](../results2/miccai-results/rsna-ich/full/segrdnet_ich_baseline_raw_logs/20261206-095855-210256/unet.md)
preserve the detailed run record.

### BHSD Dice localization

The paper reports BHSD Dice of 0.997 for normal, 0.551 IPH, 0.387 IVH, 0.225
SAH, 0.245 SDH, 0.356 EDH, and 0.460 average. The local BHSD Dice result is
not available yet; no value is filled in or inferred.

The dataset is now located at
`D:\MICCAI paper artifacts\datasets\label_192`. Inspection found 192 matching
NIfTI image and mask pairs under the nested `label_192/images/` and
`label_192/ground truths/` folders. Volumes are 512 x 512 with 24 to 60 slices,
and masks contain IDs 0 through 5. Four mask affines differ from their paired
CT affines. The preparation script detects the nested layout and resamples
those masks onto the CT voxel grid with nearest neighbor interpolation. The
conversion and evaluator have not been run, and no local Dice result exists.

See `scripts/prepare_bhsd_png.py`, `scripts/evaluate_bhsd_dice.py`, and
`docs/data_setup.md` for the current workflow. BHSD is an ICH dataset; it can
support an ICH localization experiment but does not supply DR lesion masks.

## What the current results establish

- Both baseline model families have completed APTOS validation runs in Kaggle.
- A separate SegRDNet ICH run has completed on the available `png_full`
  subset, with the sample counts and labels recorded above.
- Example heatmap files were saved. Their presence does not validate lesion
  localization or faithfulness; the figures still need a documented review.
- The current APTOS comparison is useful for choosing which architecture to
  investigate under this project setup. It does not rank the methods for every
  dataset or establish the combined method's value.
- No Approach A or Approach B comparison has been completed. No BHSD Dice
  score has been produced.

## Data and artifact locations

- APTOS and RSNA training data are mounted in Kaggle and are not stored in
  this repository.
- Historical logs and source preparation material are under
  `D:\MICCAI paper artifacts`; the short historical APTOS metrics are also
  recorded in `reports/prior_aptos_runs.json`.
- Current APTOS outputs are under `results/miccai-results/`; current ICH
  outputs are under `results2/miccai-results/`. These contain ignored run
  artifacts and should be archived or shared separately when handing off a
  checkpoint or visualization.
- Best checkpoints currently present in these ignored result folders include
  the APTOS SoftCAM and SegRDNet models and the RSNA ICH SegRDNet model. A
  fresh Git clone will not receive them.
- Paper reported values are stored in `reports/paper_metrics.json`; the
  tracked comparison table is `reports/baseline_comparison.md`. The newer
  Kaggle generated table that includes the current APTOS runs is
  `results/miccai-results/baseline_comparison.md`; it is an ignored run
  artifact and is not present in a fresh clone.

## Code organization and execution environment

- Upstream repositories are kept separate under `third_party/softcam/` and
  `third_party/chen_unet/`. Project launchers, configs, evaluation helpers,
  reports, and notes live under `scripts/`, `configs/`, `src/`, `reports/`,
  and `docs/`.
- The two vendored folders do not contain nested `.git` directories. Their
  exact upstream snapshot commits are not recorded. License changes were
  deferred at the user's request.
- The cleanup's `CHANGES_FROM_UPSTREAM.md` records path, import, and launcher
  portability edits. The Decoder 0 SoftCAM hook is experimental code whose
  source diff still needs provenance review.
- A full SoftCAM APTOS log records Python 3.13.16, PyTorch 2.11.0+cu130, and
  CUDA 13.0. Runs used Kaggle GPUs; the RSNA full run log records two Tesla T4
  GPUs. The checked in `requirements.txt` instead pins PyTorch 2.0.0+cu118 and
  has not been validated against the recorded Kaggle environment.
- All completed training runs used Kaggle. The local workflow is for
  repository maintenance and data inspection; no full local training run was
  performed.

## Next experiments

1. Preserve the baseline configs, split definitions, logs, and checkpoints.
   Keep the paper reported values separate from local project results.
2. Confirm the exact input protocol used by the selected RSNA checkpoint and
   prepare BHSD using the matching protocol before interpreting its Dice.
   Freeze any thresholds using validation data, then evaluate the held out
   masks. Record the checkpoint, split, thresholds, label map, and aggregation
   rule with the output.
3. On the DR data, run the SegRDNet baseline and a one stage Approach A model
   with identical preprocessing, split, optimizer, loss, and seeds. Then run
   the all four stage Approach A model. Compare classification and explanation
   metrics over multiple seeds.
4. Implement Approach B as a separate experimental branch or config. Preserve
   SoftCAM's classification path while adding multi stage evidence heads.
   Compare single head, summed heads, and any learned fusion only with an
   explicit description of how each map affects the grade logits.
5. Add HLoss plus ElasticNet ablations after the architecture comparison.
   Report classification metrics, annotated localization metrics where
   available, and deletion or correction tests that measure whether evidence
   affects the prediction.
6. Obtain DR lesion annotations or an agreed localization protocol before
   making claims about DR lesion localization. BHSD masks are useful for ICH
   localization and cannot substitute for fundus lesion annotations.
7. Repeat promising configurations across seeds and retain the config,
   environment, split manifest, checkpoint, metric JSON, logs, and figures for
   each run.

## Repository snapshot

At the time this note was written, the active branch is
`cleanup/research-repo-handoff` at commit `fcdc6b838b2e4697eb0826aab2cee148bba7dc2a`.
The working tree also contains uncommitted documentation, report, and BHSD
evaluation changes. The vendored author code remains under `third_party/`.
Results, checkpoints, and datasets are not intended to be part of a fresh
clone.

# DDR Decision Rule (pre-registered)

Written on Day 0, before any DDR number was computed or seen. This is the DDR
version of Kerol's APTOS rule. Thresholds are fixed now; they are not revised
after results arrive. If the merged model fails this rule, Approach A is not
claimed as a win on DDR, regardless of how close it looks.

## The rule

**Merged (SoftCAM evidence layers in the Chen & Kuo UNet decoder) beats
Chen-alone (1x1 conv classifier heads) by at least 10% relative on lesion
activation precision and sensitivity, and loses no more than 1 point of
grading QWK.**

## Definitions, fixed now

- **Model comparison:** same encoder, same decoder depth, same training
  protocol, same inputs; the only difference is decoder-stage classification
  heads (1x1 conv vs SoftCAM evidence layer).
- **Lesion precision / sensitivity:** computed on the 757 DDR images that
  carry pixel-level lesion annotations (microaneurysms, hemorrhages, hard
  exudates, soft exudates), against the "any lesion" union mask, using the
  frozen eval protocol (Algorithm 1): class thresholds from Youden index on
  validation, mask thresholds from the 0-255 grid on the tuning set.
- **Relative improvement:** `(merged - chen_alone) / chen_alone`, computed
  separately for precision and sensitivity; both must clear 10%.
- **Grading QWK:** quadratic-weighted kappa on the DDR 5-grade task
  (ungradable class dropped), same protocol for both models. Merged QWK must
  be >= chen_alone QWK - 1.0.
- **Both pooling variants:** the rule is evaluated for LSE and AVG pooling
  separately; a variant counts as a win only if it passes both lesion
  conditions and the QWK condition.

## Sanity gates (must hold before the rule is applied)

- Eval-script sanity tests pass: ground-truth-as-prediction gives Dice near
  1.0; random heatmaps give Dice near 0.
- Mask overlays confirm annotation alignment on several sampled images.

## Allowed deviations (declared now, not later)

- DDR ships no official lesion-annotated split: we define the tuning/test
  split by scan-equivalent (image), fixed seed, and freeze the CSV.
- If the 757-image set differs slightly from published counts, the actual
  count is recorded in the deviations list and the rule is unchanged.

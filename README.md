# MICCAI Paper — Weakly-Supervised DR Grading with Activation Maps

Experimental repository for replicating the method of Chen et al.,
*Beyond Classification: Elaborating Network Predictions for Better Weakly
Supervised Quantization* (SegRDNet), on the **APTOS 2019 Blindness Detection**
dataset — plus SoftCAM as a comparison baseline.

The goal: instead of only classifying diabetic-retinopathy grade, train a
network whose decoder produces per-class evidence maps that can be inspected
as heatmaps (LSE vs AVG pooling, GradCAM) and compared across training
objectives.

## Layout

| Path | What it is |
|---|---|
| `run_unet_baseline.py` | Entry point: runs the SegRDNet (UNet) APTOS baseline, auto-DDP on multi-GPU, archives raw console output. |
| `run_softcam_baseline.py` | Entry point: runs the vanilla SoftCAM APTOS baseline (final-decoder CE only, no L1/L2 activation penalty). |
| `run_aptos_baseline.py` | Runs both baselines in sequence, streaming and archiving logs. |
| `unet repo/Beyond-Classification-.../` | Adapted copy of the author's official repo (RDNet-T encoder + 4-stage UNet decoder, `fc0–fc3` + LSE/AVG pooling heads at 16→128 px). |
| `unet repo/.../train_scripts/train_aptos.py` | APTOS trainer: CE + deep supervision (`0.5/0.25/0.125/0.0625`); the cross-scale consistency MSE term is currently **commented out** (see note below). |
| `unet repo/.../train_scripts/visualize_explanations.py` | Regenerates LSE/AVG heatmaps and GradCAM overlays from trained checkpoints (`--lse-checkpoint`, `--avg-checkpoint`, `--mode maps/gradcam/both`). |
| `softcam repo/SoftCAM/` | SoftCAM reference implementation, with its own `train_aptos.py`. |
| `papers/` | Reference PDFs (Chen SegRDNet, SoftCAM). |
| `extras/` | Kaggle helpers: data loaders, stratified sampling, older runner scripts, requirements. |
| `deliverables/` | Generated slide decks comparing baselines and visualizations. |
| `logs/` | Archived run outputs. |

## Usage (Kaggle / local with GPU)

```bash
# SegRDNet baseline, LSE pooling (paper's choice)
python run_unet_baseline.py --epochs 6 --pooling lse --wandb

# Ablation: AVG pooling
python run_unet_baseline.py --epochs 6 --pooling avg

# Vanilla SoftCAM baseline
python run_softcam_baseline.py
```

After training, visualize explanations:

```bash
python "unet repo/Beyond-Classification-Elaborating-Network-Predictions-for-Better-Weakly-Supervised-Quantization/train_scripts/visualize_explanations.py" \
    --lse-checkpoint <lse_run>/best_model.pth \
    --avg-checkpoint <avg_run>/best_model.pth \
    --mode both --out-dir explanations_out
```

## Training objective status

Current `train_aptos.py` loss (stage-2 recipe from the author repo, adapted
from BCE to CE for APTOS's single-label task):

```
loss = CE(l_out_3)
     + 0.5·CE(l0) + 0.25·CE(l1) + 0.125·CE(l2) + 0.0625·CE(l3)   # deep supervision
     # + 0.5·mse(f3,f2) + 0.25·mse(f2,f1) + 0.125·mse(f1,f0)     # consistency — DISABLED
```

- **Deep supervision** is active.
- **Consistency MSE** is commented out (single marked line in `train_aptos.py`)
  so the two pooling variants can be tested without it. The `mse=` value is
  still computed and printed each epoch as a monitor-only metric. Re-enable
  the marked line to restore the full paper objective.
- Run logs state the active objective in the startup banner
  (`consistency MSE: DISABLED`) and per-epoch breakdown (`ce=`, `deep-sup=`,
  `mse=`), so archived runs are unambiguous.

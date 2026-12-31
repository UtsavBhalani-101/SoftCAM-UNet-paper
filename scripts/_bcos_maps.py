"""Two signed decompositions of a single B-cos BagNet grade logit."""
import numpy as np
import torch


def contributions(model, image, grade):
    """Return patch and pixel contributions before display scaling, excluding bias."""
    if model.training or image.shape[0] != 1:
        raise ValueError("Use eval mode with one six-channel image")
    with torch.inference_mode(False), torch.enable_grad(), model.explanation_mode():
        x = image.detach().clone().requires_grad_(True)
        maps = model.fc(model.forward_features(x))
        logit = model.avgpool(maps)[0, grade, 0, 0] + model.logit_bias
        weights, = torch.autograd.grad(logit, x)
        pixels = (weights * x.detach()).sum(dim=1)[0]
        patches = maps.detach()[0, grade]
        patches = patches / patches.numel()
        return patches.cpu().numpy(), pixels.cpu().numpy(), logit.item()


def save_comparison(path, image, grade, patches, pixels, logit, bias):
    """Red supports the selected grade, blue opposes it. Scale each view separately."""
    import matplotlib.pyplot as plt

    np.savez_compressed(path.with_suffix(".npz"), patches=patches, pixels=pixels,
                        grade=grade, logit=logit, bias=bias)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), constrained_layout=True)
    background = image.resize((pixels.shape[1], pixels.shape[0]))
    for ax in axes:
        ax.imshow(background)
        ax.axis("off")
    axes[0].set_title("Input")
    for ax, values, title in zip(axes[1:], (patches, pixels), ("BagNet patches", "B-cos pixels")):
        scale = np.percentile(np.abs(values), 99.5) or np.abs(values).max() or 1.
        normalized = np.clip(values / scale, -1, 1)
        ax.imshow(normalized, cmap="RdBu_r", vmin=-1, vmax=1,
                  extent=(-.5, pixels.shape[1]-.5, pixels.shape[0]-.5, -.5),
                  interpolation="nearest", alpha=.9 * np.abs(normalized))
        ax.set_title(f"{title}  ({values.shape[0]} x {values.shape[1]})")
    fig.suptitle(f"Predicted grade {grade}    |    Red supports    Blue opposes    |    Independent display scales")
    fig.savefig(path, dpi=150)
    plt.close(fig)

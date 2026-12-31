"""Export prediction-linked maps and sampled first-layer KAN edge functions."""
import argparse
from pathlib import Path
import numpy as np
import torch
from explain_bagnet_softcam_global_context import explain
from src.models.bagnet_softcam_kan import BagNetSoftCAMKAN


def plot_functions(checkpoint,output):
    import matplotlib.pyplot as plt
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    cfg=state["config"]
    if cfg["evidence_head"]!="kan": return
    model=BagNetSoftCAMKAN(head="kan",bottleneck=cfg["kan_bottleneck"],
        hidden=cfg["kan_hidden"],grid_size=cfg["kan_grid"],chunk_size=cfg["spatial_chunk"])
    model.load_state_dict(state["model"])
    layer=model.evidence_head[0]
    x=torch.linspace(-3,3,201)
    with torch.no_grad():
        basis=layer.basis(x.tanh()[:,None])[:,0]
        strength=layer.coefficients.square().sum(-1)+layer.base.square()
        indices=strength.flatten().topk(min(6,strength.numel())).indices
        fig,axes=plt.subplots(2,3,figsize=(12,6))
        curves={}
        for ax,index in zip(axes.flat,indices):
            o,i=divmod(int(index),layer.base.shape[1])
            y=layer.base[o,i]*torch.nn.functional.silu(x.tanh())+basis@layer.coefficients[o,i]
            curves[f"edge_{i}_to_{o}"]=y.numpy()
            ax.plot(x.numpy(),y.numpy())
            ax.set_title(f"Latent channel {i} to hidden unit {o}")
        fig.supxlabel("Projected feature value before tanh")
        fig.supylabel("Edge function output, excluding bias")
        fig.tight_layout()
        fig.savefig(output.with_name(output.stem+"_functions.png"),dpi=140)
        plt.close(fig)
        np.savez_compressed(output.with_name(output.stem+"_functions.npz"),x=x.numpy(),**curves)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","image","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    explain(args.checkpoint,args.image,args.output)
    plot_functions(args.checkpoint,args.output)

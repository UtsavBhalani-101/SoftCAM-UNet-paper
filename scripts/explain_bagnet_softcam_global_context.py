"""Save signed contributions at each native scale for one image."""
import argparse
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from torchvision import transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models.bagnet_softcam_global_context import BagNetSoftCAMGlobalContext


def explain(checkpoint, image_path, output):
    state = torch.load(checkpoint,map_location="cpu",weights_only=False)
    config = state["config"]
    if config.get("architecture")=="softcam_chen":
        from src.models.softcam_chen_decoder import SoftCAMChenDecoder
        model = SoftCAMChenDecoder(pretrained=False, variant=config["decoder_variant"], pooling=config.get("pooling","avg"),
                                  lse_r=config.get("lse_r",3.)).eval()
    elif config.get("architecture")=="bagnet_kan":
        from src.models.bagnet_softcam_kan import BagNetSoftCAMKAN
        model = BagNetSoftCAMKAN(head=config["evidence_head"],bottleneck=config["kan_bottleneck"],
            hidden=config["kan_hidden"],grid_size=config["kan_grid"],
            chunk_size=config["spatial_chunk"]).eval()
    elif config.get("architecture")=="proto_bagnet":
        from src.models.proto_bagnet_softcam import ProtoBagNetSoftCAM
        model=ProtoBagNetSoftCAM(channels=config["proto_channels"],
            per_class=config["prototypes_per_class"],topk=config["proto_topk"]).eval()
    else:
        model = BagNetSoftCAMGlobalContext(mode=config["mode"]).eval()
    model.load_state_dict(state["model"])
    size = config["size"]
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    # Match validation geometry, including center crop.
    background = T.CenterCrop(size)(T.Resize(size)(original))
    x = T.Compose([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])(background)[None]
    with torch.no_grad():
        result = model(x)
    grade = int(result["logits"].argmax(1))
    arrays = {}
    offsets = {}
    for i,name in enumerate(model.active_names):
        raw = result["maps"][name][0,grade]
        if hasattr(model,"spatial_decomposition"):
            evidence, correction = model.spatial_decomposition(raw)
            arrays[name] = (evidence*result["weights"][i,grade]).numpy()
            offsets[name] = float(correction*result["weights"][i,grade])
        else:
            arrays[name] = (raw*result["weights"][i,grade]/raw.numel()).numpy()
            offsets[name] = 0.
    reconstructed = sum(float(a.sum()) for a in arrays.values())+sum(offsets.values())+model.bias[grade].detach().item()
    np.testing.assert_allclose(reconstructed,result["logits"][0,grade].item(),rtol=1e-4,atol=1e-5)
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output.with_suffix(".npz"),**arrays,grade=grade, pooling_offset=sum(offsets.values()),
                        scale_offsets=np.array(list(offsets.values())),
                        pooling=config.get("pooling","avg"),
                        logit=result["logits"][0,grade].item(),bias=model.bias[grade].item())
    fig,axes=plt.subplots(1,len(arrays)+1,figsize=(4*(len(arrays)+1),4))
    axes[0].imshow(background)
    axes[0].set_title("Model input")
    for ax,(name,values) in zip(axes[1:],arrays.items()):
        scale = np.abs(values).max() or 1.
        ax.imshow(background)
        ax.imshow(values/scale,cmap="RdBu_r",vmin=-1,vmax=1,alpha=.6,
                  extent=(-.5,size-.5,size-.5,-.5),interpolation="nearest")
        ax.set_title(f"{name} evidence {values.sum():.3f}, offset {offsets[name]:.3f}")
    for ax in axes: ax.axis("off")
    fig.suptitle(f"Grade {grade} | Red supports, blue opposes | Independent display scales")
    fig.tight_layout()
    fig.savefig(output,dpi=140)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    explain(args.checkpoint,args.image,args.output)

"""Export grade evidence and query-to-prototype patch comparisons."""
import argparse
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms as T
from explain_bagnet_softcam_global_context import explain
from run_bagnet_softcam_global_context_aptos import build_model
from project_proto_bagnet_softcam import display_image


def explain_prototypes(checkpoint,image_path,output):
    import matplotlib.pyplot as plt
    explain(checkpoint,image_path,output)
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if not state.get("projected"):
        print("Evidence exported. Project prototypes first to show real training exemplars.")
        return
    cfg=state["config"]
    model=build_model(argparse.Namespace(**cfg)).eval()
    model.load_state_dict(state["model"])
    with Image.open(image_path) as source: image=source.convert("RGB")
    image=T.CenterCrop(cfg["size"])(T.Resize(cfg["size"])(image))
    x=T.Compose([T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])(image)
    with torch.no_grad(): out=model(x[None])
    grade=int(out["logits"].argmax())
    ids=torch.where(model.prototype_classes==grade)[0].tolist()
    fig,axes=plt.subplots(len(ids),2,figsize=(6,3*len(ids)),squeeze=False)
    for row,p in enumerate(ids):
        similarity=out["similarities"][0,p]
        position=int(similarity.argmax())
        y,xpos=divmod(position,similarity.shape[-1])
        query=image.crop((xpos*8,y*8,xpos*8+33,y*8+33))
        with Image.open(checkpoint.parent/f"prototype_{p}.png") as source:
            axes[row,1].imshow(source.copy())
        axes[row,0].imshow(query)
        axes[row,0].set_title(f"Closest query patch, similarity {similarity.max():.3f}")
        axes[row,1].set_title(f"Training prototype {p}, grade {grade}")
        for ax in axes[row]: ax.axis("off")
    fig.suptitle("Strongest match per prototype; prediction uses top-k matches")
    fig.tight_layout()
    fig.savefig(output.with_name(output.stem+"_prototypes.png"),dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","image","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    explain_prototypes(a.checkpoint,a.image,a.output)

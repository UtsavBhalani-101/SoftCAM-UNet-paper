"""Project prototypes onto same-class TRAINING features and evaluate the changed model."""
import argparse
import json
from pathlib import Path
import torch
from torchvision.transforms.functional import to_pil_image
from torch.utils.data import DataLoader,Subset
from run_bagnet_softcam_global_context_aptos import Images,build_model,evaluate,dump


def display_image(x):
    return to_pil_image((x.cpu()*torch.tensor([.229,.224,.225])[:,None,None]
                        +torch.tensor([.485,.456,.406])[:,None,None]).clamp(0,1))


def project(checkpoint,data_dir,output):
    if output.exists(): raise ValueError("Choose a new projection output directory")
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    cfg=state["config"]
    if cfg["architecture"]!="proto_bagnet": raise ValueError("Not a prototype checkpoint")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=build_model(argparse.Namespace(**cfg)).to(device).eval()
    model.load_state_dict(state["model"])
    split=json.loads((checkpoint.parent/"split.json").read_text())
    dataset=Images(data_dir,cfg["size"],False)
    best=torch.full((len(model.prototypes),),float("inf"),device=device)
    replacements=model.prototypes.detach().clone()
    patches={}
    metadata={}
    with torch.no_grad():
        for index in split["train"]:
            x,label=dataset[index]
            out=model(x[None].to(device))
            for p in torch.where(model.prototype_classes==label)[0].tolist():
                distance,position=out["distances"][0,p].flatten().min(0)
                if distance<best[p]:
                    row,col=divmod(int(position),out["features"].shape[-1])
                    best[p]=distance
                    replacements[p]=out["features"][0,:,row,col]
                    patches[p]=display_image(x).crop((col*8,row*8,col*8+33,row*8+33))
                    metadata[str(p)]={"grade":label,"training_index":index,
                        "image_id":str(dataset.df.iloc[index].id_code),"row":row,"column":col,
                        "distance_before_projection":float(distance)}
    if not torch.isfinite(best).all():
        raise ValueError("At least one prototype class is absent from the training split")
    output.mkdir(parents=True)
    for p,image in patches.items(): image.save(output/f"prototype_{p}.png")
    loader=DataLoader(Subset(dataset,split["validation"]),batch_size=1)
    before=evaluate(model,loader,device)
    with torch.no_grad(): model.prototypes.copy_(replacements)
    after=evaluate(model,loader,device)
    # Projection changes the model. Keep original training checkpoint untouched.
    torch.save({"model":model.state_dict(),"config":cfg,"projected":True},output/"projected_model.pt")
    dump(output/"prototype_sources.json",metadata)
    dump(output/"projection_metrics.json",{"before":before,"after":after})
    dump(output/"split.json",split)
    print("Saved projected checkpoint and measured validation change:",output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","data-dir","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    project(args.checkpoint,args.data_dir,args.output)

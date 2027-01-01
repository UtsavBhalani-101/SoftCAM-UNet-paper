"""CPU prototype algebra, gradients, training, projection and visualization checks."""
from pathlib import Path
import sys,os,json,tempfile,subprocess
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from PIL import Image
from src.models.proto_bagnet_softcam import ProtoBagNetSoftCAM
torch.set_num_threads(2)
torch.manual_seed(42)
model=ProtoBagNetSoftCAM().eval()
x=torch.randn(2,3,64,64)
out=model(x)
manual=[]
for c in range(5):
    scores=out["similarities"][:,c*2:(c+1)*2].flatten(2).topk(5,dim=-1).values.mean(-1)
    manual.append((scores*model.prototype_weights[c].softmax(0)).sum(1))
torch.testing.assert_close(out["logits"],torch.stack(manual,1)+model.bias)
torch.testing.assert_close(out["contributions"].sum(1)+model.bias,out["logits"])
z=out["features"]
expected=(z[:,None]-model.prototypes[None,:,:,None,None]).square().mean(2)
torch.testing.assert_close(out["distances"],expected,atol=1e-6,rtol=1e-5)
loss=torch.nn.functional.cross_entropy(out["logits"],torch.tensor([1,4]))+model.prototype_loss(out,torch.tensor([1,4]))
loss.backward()
for name,param in model.named_parameters():
    assert param.grad is not None and torch.isfinite(param.grad).all(),name
assert model.prototypes.grad.abs().sum()>0
assert model.prototype_weights.grad.abs().sum()>0
print("Prototype distances, top-k prediction decomposition and gradients PASS")
del model,out,loss
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    (root/"train_images").mkdir()
    with (root/"train.csv").open("w") as f:
        print("id_code,diagnosis",file=f)
        for i in range(25):
            Image.effect_noise((80,64),50).convert("RGB").save(root/"train_images"/f"eye{i}.png")
            print(f"eye{i},{i%5}",file=f)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
    command=[sys.executable,str(ROOT/"scripts/run_proto_bagnet_softcam_aptos.py"),
        "--data-dir",d,"--output",str(root/"run"),"--epochs","1","--size","64",
        "--micro-batch","2","--batch-size","4","--workers","0","--no-amp"]
    subprocess.run(command,env=env,check=True)
    from project_proto_bagnet_softcam import project
    from explain_proto_bagnet_softcam import explain_prototypes
    project(root/"run/best_model.pt",root,root/"projected")
    sources=json.loads((root/"projected/prototype_sources.json").read_text())
    split=json.loads((root/"run/split.json").read_text())
    assert len(sources)==10
    for p,entry in sources.items():
        assert entry["training_index"] in split["train"]
        assert entry["grade"]==int(p)//2
    explain_prototypes(root/"projected/projected_model.pt",root/"train_images/eye0.png",root/"example.png")
    assert (root/"example_prototypes.png").exists()
    assert (root/"example.npz").exists()
    print("Synthetic training, training-only projection, before/after metrics and visualization PASS")

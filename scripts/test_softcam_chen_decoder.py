"""CPU tests of architectural differences, evidence and training."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from PIL import Image
from src.models.softcam_chen_decoder import SoftCAMChenDecoder
from models.model_segrdnet import SoftCAMHead

torch.set_num_threads(2)
torch.manual_seed(42)
# A plain 1x1 replacement is exactly equivalent when weights match.
head=SoftCAMHead(8,5)
plain=torch.nn.Conv2d(8,5,1)
plain.load_state_dict(head.classifier.state_dict())
features=torch.randn(2,8,4,4)
logits,maps=head(features)
torch.testing.assert_close(logits,plain(features).mean((-2,-1)))

baseline=SoftCAMChenDecoder(variant="baseline").eval()
fusion=SoftCAMChenDecoder(variant="fusion_only").eval()
refined=SoftCAMChenDecoder(variant="refined").eval()
for model in (fusion,refined):
    state=model.state_dict()
    shared={k:v for k,v in baseline.state_dict().items() if k in state and state[k].shape==v.shape}
    model.load_state_dict(shared,strict=False)
for pooling in ("avg","lse"):
    refined.pooling=pooling
    values=torch.randn(2,5,8,8)*10
    evidence,offset=refined.spatial_decomposition(values)
    torch.testing.assert_close(evidence.sum((-2,-1))+offset,refined.pool_map(values))
refined.pooling="lse"
x=torch.randn(2,3,64,64)
with torch.no_grad():
    b=baseline(x)
    f=fusion(x)
    r=refined(x)
    torch.testing.assert_close(b["logits"],baseline.pool_map(b["maps"]["decoder3"]))
    for name in baseline.active_names:
        torch.testing.assert_close(b["maps"][name],f["maps"][name])
    assert not torch.allclose(b["logits"],f["logits"],atol=1e-6)
    assert not torch.allclose(b["maps"]["decoder3"],r["maps"]["decoder3"],atol=1e-6)
    print("Matched-weight fusion logit difference",float((b["logits"]-f["logits"]).abs().max()))
    print("Matched-weight refined final-map difference",float((b["maps"]["decoder3"]-r["maps"]["decoder3"]).abs().max()))
    torch.testing.assert_close(r["logits"],r["contributions"].sum(1)+refined.bias)
    torch.testing.assert_close(refined.sparsity(r),refined.sparsity(
        {"maps":{k:torch.cat([v,v]) for k,v in r["maps"].items()}}))

out=refined(x)
target=torch.tensor([1,4])
loss=torch.nn.functional.cross_entropy(out["logits"],target)+refined.auxiliary(out,target)
loss=loss+1e-4*refined.sparsity(out)+1e-4*refined.elastic_l2(out)+refined.consistency(out)
loss.backward()
for name,param in refined.named_parameters():
    assert param.grad is not None and torch.isfinite(param.grad).all(),name
assert refined.decoder.softcam_decoder0.refiner.layers[0].weight.grad.abs().sum()>0
assert refined.fusion_weights.grad.abs().sum()>0
print("All trainable parameters have finite gradients; evidence algebra PASS")
del baseline,fusion,refined,b,f,r,out,loss
gc.collect()

with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    (root/"train_images").mkdir()
    with (root/"train.csv").open("w") as file:
        print("id_code,diagnosis",file=file)
        for i in range(20):
            Image.effect_noise((80,64),40).convert("RGB").save(root/"train_images"/f"eye{i}.png")
            print(f"eye{i},{i%5}",file=file)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
    command=[sys.executable,str(ROOT/"scripts/run_softcam_chen_decoder_aptos.py"),
             "--data-dir",d,"--output",str(root/"run"),"--epochs","1","--size","64",
             "--micro-batch","2","--batch-size","4","--workers","0","--no-amp","--consistency"]
    subprocess.run(command,env=env,check=True)
    checkpoint=root/"run/best_model.pt"
    assert checkpoint.exists()
    from explain_bagnet_softcam_global_context import explain
    explain(checkpoint,root/"train_images/eye0.png",root/"evidence.png")
    assert (root/"evidence.npz").exists()
    subprocess.run(command+["--resume",str(root/"run/checkpoint.pt")],env=env,check=True)
    print("Synthetic APTOS training, checkpoint restore and four-scale visualization PASS")

"""CPU spline correctness, spatial independence, gradients and training checks."""
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import torch
import numpy as np
from scipy.interpolate import BSpline
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.bagnet_softcam_kan import BagNetSoftCAMKAN,SplineKANLinear

torch.set_num_threads(2)
torch.manual_seed(42)
layer=SplineKANLinear(2,3)
points=torch.linspace(-.999,.999,100)
actual=layer.basis(points[:,None])[:,0].detach().numpy()
expected=BSpline.design_matrix(points.numpy(),layer.knots.numpy(),3).toarray()
np.testing.assert_allclose(actual,expected,atol=2e-7)
np.testing.assert_allclose(actual.sum(1),1.,atol=2e-7)
counts=[]
for head in ("kan","mlp"):
    torch.manual_seed(42)
    model=BagNetSoftCAMKAN(head=head,chunk_size=3).eval()
    counts.append(sum(p.numel() for p in model.evidence_head.parameters()))
    features=torch.randn(2,16,3,3,requires_grad=True)
    chunked=model.head_maps(features)
    model.chunk_size=1000
    dense=model.head_maps(features)
    torch.testing.assert_close(chunked,dense)
    changed=features.detach().clone()
    changed[:,:,0,0]+=1
    modified=model.head_maps(changed)
    torch.testing.assert_close(modified[:,:,1:,1:],dense[:,:,1:,1:])
    model.train()
    model.chunk_size=3
    out=model(torch.randn(2,3,64,64))
    torch.testing.assert_close(out["logits"],out["maps"]["local"].mean((-2,-1))+model.bias)
    loss=torch.nn.functional.cross_entropy(out["logits"],torch.tensor([1,4]))+4e-6*model.sparsity(out)
    loss.backward()
    for name,p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert model.projection.weight.grad.abs().sum()>0
    if head=="kan": assert model.evidence_head[0].coefficients.grad.abs().sum()>0
    model.eval().to("meta")
    shape=model(torch.empty(1,3,512,512,device="meta"))["maps"]["local"].shape
    assert tuple(shape)==(1,5,60,60)
    print(head,"PASS",counts[-1],"head parameters")
    del model,out,loss
assert abs(counts[0]-counts[1])/counts[0]<.01
print("B-splines agree with SciPy; spatial independence and parameter matching PASS")

with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    (root/"train_images").mkdir()
    with (root/"train.csv").open("w") as f:
        print("id_code,diagnosis",file=f)
        for i in range(20):
            Image.effect_noise((80,64),40).convert("RGB").save(root/"train_images"/f"eye{i}.png")
            print(f"eye{i},{i%5}",file=f)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="2")
    command=[sys.executable,str(ROOT/"scripts/run_bagnet_softcam_kan_aptos.py"),
             "--data-dir",d,"--output",str(root/"run"),"--epochs","1","--size","64",
             "--micro-batch","2","--batch-size","4","--workers","0","--no-amp"]
    subprocess.run(command,env=env,check=True)
    from explain_bagnet_softcam_global_context import explain
    from explain_bagnet_softcam_kan import plot_functions
    checkpoint=root/"run/best_model.pt"
    explain(checkpoint,root/"train_images/eye0.png",root/"evidence.png")
    plot_functions(checkpoint,root/"evidence.png")
    assert (root/"evidence_functions.png").exists()
    subprocess.run(command+["--resume",str(root/"run/checkpoint.pt")],env=env,check=True)
    print("Synthetic training, restore, evidence maps and KAN function plots PASS")

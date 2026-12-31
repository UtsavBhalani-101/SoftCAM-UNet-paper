"""CPU checks for evidence algebra, gradients, checkpoint loading and training."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from src.models.bagnet_softcam_global_context import BagNetSoftCAMGlobalContext

torch.set_num_threads(2)
torch.manual_seed(42)
for mode in ("fusion","local","global"):
    model = BagNetSoftCAMGlobalContext(mode=mode).eval()
    x = torch.randn(2,3,64,64)
    out = model(x)
    assert out["logits"].shape == (2,5)
    torch.testing.assert_close(out["weights"].sum(0),torch.ones(5))
    reconstructed = model.bias.expand(2,-1).clone()
    for i,name in enumerate(model.active_names):
        reconstructed = reconstructed + out["maps"][name].mean((-2,-1))*out["weights"][i]
    torch.testing.assert_close(out["logits"],reconstructed)
    loss = torch.nn.functional.cross_entropy(out["logits"],torch.tensor([1,4])) + 4e-6*BagNetSoftCAMGlobalContext.sparsity(out)
    loss.backward()
    for name,param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert model.bias.grad.abs().sum()>0
    if mode=="fusion":
        for head in (model.local_head,model.mid_head,model.deep_head):
            assert head.weight.grad.abs().sum()>0
        assert model.fusion_weights.grad.abs().sum()>0
    print(mode, "algebra and gradients PASS")
    del model,out,loss

model = BagNetSoftCAMGlobalContext().to("meta").eval()
out = model(torch.empty(1,3,512,512,device="meta"))
assert [tuple(m.shape[-2:]) for m in out["maps"].values()]==[(60,60),(32,32),(16,16)]
del model,out
archive=Path.home()/"Downloads/sparse_aptos_results.zip"
if archive.exists():
    with zipfile.ZipFile(archive) as z:
        name=next(n for n in z.namelist() if n.endswith("best_validation_weights_kappa.pt") and "smoke" not in n)
        state=torch.load(io.BytesIO(z.read(name)),map_location="cpu",weights_only=True)
    model=BagNetSoftCAMGlobalContext(mode="local").eval()
    model.load_sparse_local(state)
    with torch.no_grad():
        expected=model.local_head(model.local(torch.randn(1,3,64,64)))
    assert expected.shape[1]==5
    print("Archived Sparse checkpoint strict load PASS")
    del model,state,expected

with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    (root/"train_images").mkdir()
    with (root/"train.csv").open("w") as f:
        print("id_code,diagnosis", file=f)
        for i in range(20):
            Image.effect_noise((80,64),40).convert("RGB").save(root/"train_images"/f"eye{i}.png")
            print(f"eye{i},{i%5}", file=f)
    cmd=[sys.executable,str(ROOT/"scripts/run_bagnet_softcam_global_context_aptos.py"),"--data-dir",d,
         "--output",str(root/"run"),"--size","64","--micro-batch","2","--batch-size","4",
         "--workers","0","--epochs","1","--no-amp"]
    env=dict(os.environ,OMP_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="")
    subprocess.run(cmd,env=env,check=True)
    state=torch.load(root/"run/checkpoint.pt",map_location="cpu",weights_only=False)
    assert state["epoch"]==1
    assert (root/"run/best_model.pt").exists()
    from explain_bagnet_softcam_global_context import explain
    explain(root/"run/best_model.pt", root/"train_images/eye0.png", root/"evidence.png")
    assert (root/"evidence.npz").exists()
    metrics=json.loads((root/"run/epoch_01.json").read_text())
    assert len(metrics["validation"]["confusion_matrix"])==5
    subprocess.run(cmd+["--resume",str(root/"run/checkpoint.pt")],env=env,check=True)
    print("Training, metrics, checkpoint and resume PASS")

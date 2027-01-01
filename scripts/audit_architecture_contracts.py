"""Independent, CPU-only contract checks for the 2027-01-01 design audit."""
import ast
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
torch.set_num_threads(2)
torch.manual_seed(42)
from src.models.bcos_bagnet33 import bcos_bagnet33, BcosConv2d, BatchNorm2dUncenteredNoBias
from _bcos_maps import contributions

results = {}
local = ast.parse((ROOT / "src/models/bcos_bagnet33.py").read_text())
official = ast.parse((ROOT / "third_party/B-cos-v2/extra/minimal_bcos_resnet.py").read_text())
for name in ("BcosConv2d", "BatchNorm2dUncenteredNoBias"):
    a = next(n for n in local.body if isinstance(n, ast.ClassDef) and n.name == name)
    b = next(n for n in official.body if isinstance(n, ast.ClassDef) and n.name == name)
    assert ast.dump(a) == ast.dump(b), name
    results[name + "_matches_vendored_reference"] = True

model = bcos_bagnet33().eval()
results["bcos_convolutions"] = sum(isinstance(m, BcosConv2d) for m in model.modules())
results["ordinary_convolutions"] = sum(isinstance(m, torch.nn.Conv2d) and not isinstance(m, BcosConv2d) for m in model.modules())
assert results["ordinary_convolutions"] == 0
for layer in model.modules():
    if isinstance(layer, BatchNorm2dUncenteredNoBias):
        layer.running_var.fill_(.05)
x = torch.rand(1, 6, 64, 64, requires_grad=True)
patch_map = model.fc(model.forward_features(x))
grad, = torch.autograd.grad(patch_map[0, 0, 1, 2], x)
support = grad.abs().sum((0, 1)).nonzero()
box = [support[:, 0].min().item(), support[:, 1].min().item(),
       support[:, 0].max().item() + 1, support[:, 1].max().item() + 1]
assert box == [8, 16, 41, 49], box
results["bcos_patch_row1_col2_input_box_yx"] = box
patches, pixels, logit = contributions(model, x.detach(), 0)
for values in (patches, pixels):
    torch.testing.assert_close(torch.tensor(float(values.sum()) + model.logit_bias),
                               torch.tensor(logit), rtol=2e-4, atol=1e-6)
results["bcos_both_decompositions_reconstruct_logit"] = True
del model, x, patch_map, grad

from src.models.proto_bagnet_softcam import ProtoBagNetSoftCAM
proto = ProtoBagNetSoftCAM(channels=3, per_class=2, topk=5)
z = torch.rand(2, 3, 4, 4, requires_grad=True)
out = proto.from_features(z)
manual = (z[:, None] - proto.prototypes[None, :, :, None, None]).square().mean(2)
torch.testing.assert_close(out["distances"], manual, rtol=2e-5, atol=1e-6)
assert proto.sparsity(out).item() == 0
assert torch.all(out["similarities"] > 0)
results["prototype_distances_match_direct_calculation"] = True
results["prototype_sparsity_loss"] = 0
results["prototype_pre_topk_similarities_all_positive"] = True
del proto, out, z

from src.models.softcam_chen_decoder import SoftCAMChenDecoder
# Exercise the pooling formulas without constructing an encoder.
pooler = SoftCAMChenDecoder.__new__(SoftCAMChenDecoder)
pooler.pooling, pooler.lse_r = "lse", 3.
values = torch.randn(2, 5, 4, 4)
expected = (values.mul(3).exp().mean((-2, -1))).log() / 3
actual = pooler.pool_map(values)
evidence, correction = pooler.spatial_decomposition(values)
torch.testing.assert_close(actual, expected)
torch.testing.assert_close(evidence.sum((-2, -1)) + correction, actual)
results["lse_matches_direct_log_mean_exp"] = True
results["lse_evidence_plus_offset_reconstructs_score"] = True
print(json.dumps(results, indent=2))

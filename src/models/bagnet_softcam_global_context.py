"""BagNet + SoftCAM + multi-scale global context with additive fusion of local BagNet and two global ResNet evidence scales."""
import importlib.util
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18


class BagNetSoftCAMGlobalContext(nn.Module):
    names = ("local", "global_mid", "global_deep")

    def __init__(self, classes=5, mode="fusion"):
        super().__init__()
        if mode not in ("fusion", "local", "global"):
            raise ValueError(mode)
        self.mode = mode
        path = Path(__file__).resolve().parents[2] / "third_party/bag-of-local-features-models/bagnets/pytorchnet.py"
        spec = importlib.util.spec_from_file_location("bagnet_global_context_reference", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if mode != "global":
            bag = module.bagnet33(pretrained=False)
            # Explicit stages avoid depending on child-module ordering.
            self.local = nn.Sequential(bag.conv1, bag.conv2, bag.bn1, bag.relu,
                                       bag.layer1, bag.layer2, bag.layer3, bag.layer4)
            self.local_head = nn.Conv2d(2048, classes, 1)
        if mode != "local":
            net = resnet18(weights=None)
            self.global_mid = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                            net.layer1, net.layer2, net.layer3)
            self.global_deep = net.layer4
            self.mid_head = nn.Conv2d(256, classes, 1)
            self.deep_head = nn.Conv2d(512, classes, 1)
        self.active_names = (self.names if mode == "fusion" else
                             ("local",) if mode == "local" else self.names[1:])
        self.fusion_weights = nn.Parameter(torch.zeros(len(self.active_names), classes))
        self.bias = nn.Parameter(torch.zeros(classes))

    def forward(self, x):
        maps = {}
        if self.mode != "global":
            maps["local"] = self.local_head(self.local(x))
        if self.mode != "local":
            mid = self.global_mid(x)
            maps["global_mid"] = self.mid_head(mid)
            maps["global_deep"] = self.deep_head(self.global_deep(mid))
        weights = self.fusion_weights.softmax(dim=0)
        scores = torch.stack([maps[name].mean((-2, -1)) for name in self.active_names], dim=1)
        contributions = scores * weights.unsqueeze(0)
        return {"logits": contributions.sum(1) + self.bias, "maps": maps,
                "contributions": contributions, "weights": weights}

    @staticmethod
    def sparsity(output):
        # Corrected baseline convention, on local evidence only.
        if "local" in output["maps"]:
            return output["maps"]["local"].float().abs().flatten(1).sum(1).mean()
        return output["logits"].new_zeros(())

    def load_sparse_local(self, state):
        """Load a Sparse BagNet-v2 state dict, strictly, without touching global weights."""
        if self.mode == "global":
            raise ValueError("Global-only model has no local branch")
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.local.load_state_dict({k.removeprefix("sequential."): v for k,v in state.items()
                                    if k.startswith("sequential.")}, strict=True)
        self.local_head.load_state_dict({k.removeprefix("conv2."): v for k,v in state.items()
                                         if k.startswith("conv2.")}, strict=True)

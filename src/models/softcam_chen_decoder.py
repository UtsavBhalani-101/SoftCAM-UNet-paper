"""SoftCAM with a feature-refining Chen decoder and additive multi-scale evidence."""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

CHEN = Path(__file__).resolve().parents[2] / "third_party/chen_unet"
if str(CHEN) not in sys.path:
    sys.path.insert(0, str(CHEN))
from models.model_segrdnet import SegRDNet


class SoftCAMChenDecoder(nn.Module):
    active_names = ("decoder0", "decoder1", "decoder2", "decoder3")

    def __init__(self, classes=5, pretrained=False, variant="refined"):
        super().__init__()
        if variant not in ("refined", "fusion_only", "baseline"):
            raise ValueError(variant)
        self.variant = variant
        self.decoder = SegRDNet(num_classes=classes, pooling="avg",
            pretrained=pretrained, use_softcam_decoder0=variant=="refined",
            softcam_decoder0_mode="c")
        # The encoder classifier and separate auxiliary head are unused by the decoder.
        self.decoder.model.head = nn.Identity()
        self.decoder.head = nn.Identity()
        if variant=="refined":
            self.decoder.fc0 = nn.Identity()
        if variant!="baseline":
            self.fusion_weights = nn.Parameter(torch.zeros(4,classes))
        self.bias = nn.Parameter(torch.zeros(classes), requires_grad=variant!="baseline")

    def forward(self, x):
        values = self.decoder(x, return_evidence=True)
        maps = dict(zip(self.active_names, values))
        scores = torch.stack([m.mean((-2,-1)) for m in values],dim=1)
        if self.variant=="baseline":
            weights = scores.new_zeros(4,scores.shape[-1])
            weights[-1] = 1
        else:
            weights = self.fusion_weights.softmax(0)
        parts = scores*weights[None]
        return {"maps":maps,"logits":parts.sum(1)+self.bias,
                "weights":weights,"contributions":parts,"scale_logits":scores}

    @staticmethod
    def sparsity(output):
        # Mean over samples, channels, pixels and scales avoids resolution/batch dependence.
        return torch.stack([m.float().abs().mean() for m in output["maps"].values()]).mean()

    @staticmethod
    def elastic_l2(output):
        return torch.stack([m.float().square().mean() for m in output["maps"].values()]).mean()

    @staticmethod
    def auxiliary(output, target):
        # Match Chen deep-supervision order from finest to coarsest.
        return sum(w*F.cross_entropy(output["scale_logits"][:,i],target)
                   for w,i in zip((.5,.25,.125,.0625),(3,2,1,0)))

    @staticmethod
    def consistency(output):
        maps = list(output["maps"].values())
        return sum(w*F.mse_loss(F.adaptive_avg_pool2d(maps[i].float(),maps[i-1].shape[-2:]),
                               maps[i-1].float())
                   for w,i in zip((.5,.25,.125),(3,2,1)))

"""SoftCAM with a feature-refining Chen decoder and additive multi-scale evidence."""
from pathlib import Path
import sys
import math
import torch
from torch import nn
import torch.nn.functional as F

CHEN = Path(__file__).resolve().parents[2] / "third_party/chen_unet"
if str(CHEN) not in sys.path:
    sys.path.insert(0, str(CHEN))
from models.model_segrdnet import SegRDNet


class SoftCAMChenDecoder(nn.Module):
    active_names = ("decoder0", "decoder1", "decoder2", "decoder3")

    def __init__(self, classes=5, pretrained=False, variant="refined", pooling="lse", lse_r=3.0):
        super().__init__()
        if variant not in ("refined", "fusion_only", "baseline"):
            raise ValueError(variant)
        self.variant = variant
        if pooling not in ("avg", "lse") or not math.isfinite(lse_r) or lse_r <= 0:
            raise ValueError("Pooling must be avg/lse with finite positive lse_r")
        self.pooling, self.lse_r = pooling, lse_r
        self.decoder = SegRDNet(num_classes=classes, pooling=pooling,
            pretrained=pretrained, use_softcam_decoder0=variant=="refined",
            softcam_decoder0_mode="c")
        # The encoder classifier and separate auxiliary head are unused by the decoder.
        self.decoder.model.head = nn.Identity()
        self.decoder.head = nn.Identity()
        # Pool maps explicitly here; legacy per-scale pooling biases are unused.
        for index in range(4):
            setattr(self.decoder, f"lse{index}", nn.Identity())
        if variant=="refined":
            self.decoder.fc0 = nn.Identity()
        if variant!="baseline":
            self.fusion_weights = nn.Parameter(torch.zeros(4,classes))
        self.bias = nn.Parameter(torch.zeros(classes), requires_grad=variant!="baseline")

    def forward(self, x):
        values = self.decoder(x, return_evidence=True)
        maps = dict(zip(self.active_names, values))
        scores = torch.stack([self.pool_map(m) for m in values],dim=1)
        if self.variant=="baseline":
            weights = scores.new_zeros(4,scores.shape[-1])
            weights[-1] = 1
        else:
            weights = self.fusion_weights.softmax(0)
        parts = scores*weights[None]
        return {"maps":maps,"logits":parts.sum(1)+self.bias,
                "weights":weights,"contributions":parts,"scale_logits":scores}

    def pool_map(self, values):
        flat = values.float().flatten(-2)
        if self.pooling == "avg":
            return flat.mean(-1)
        return (torch.logsumexp(self.lse_r*flat,dim=-1)-math.log(flat.shape[-1]))/self.lse_r

    def spatial_decomposition(self, values):
        """Weighted evidence plus explicit entropy correction equals pooled score.

        This is an algebraic allocation, not a pixel perturbation attribution.
        """
        flat = values.float().flatten(-2)
        if self.pooling == "avg":
            return values.float()/flat.shape[-1], flat.new_zeros(flat.shape[:-1])
        log_q = (self.lse_r*flat).log_softmax(-1)
        q = log_q.exp()
        evidence = (q*flat).reshape_as(values)
        correction = -(q*(log_q+math.log(flat.shape[-1]))).sum(-1)/self.lse_r
        return evidence, correction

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

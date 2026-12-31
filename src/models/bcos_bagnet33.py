"""B-cos ResNet-50 with BagNet-33 wiring: "B-cos BagNet-33".

Combines two reference implementations, both vendored under third_party/:

- B-cos v2 layers, copied verbatim from
  third_party/B-cos-v2/extra/minimal_bcos_resnet.py
  (BcosConv2d with dynamic scaling, BatchNorm2dUncenteredNoBias, no ReLU,
  1x1 B-cos conv classifier + logit bias). Layer types are unchanged.
- BagNet-33 wiring from
  third_party/bag-of-local-features-models/bagnets/pytorchnet.py
  (1x1 + 3x3 unpadded stem, 3x3 middle conv with padding=0 only in the
  first block of each stage — kernel3=[1,1,1,1] is a per-stage count in
  BagNet — stage strides [2, 2, 2, 1], residual cropping to absorb the
  map shrinkage caused by unpadded convs).

The result is a BagNet receptive field (33x33 pixels) built entirely from
B-cos layers, with 6 input channels (RGB + inverted RGB), a 5-class
classifier, and a large final feature map (60x60 at 512x512 input) so the
classifier pools a grid of local patch votes.
"""
import contextlib
import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["BcosBagNet", "bcos_bagnet33"]


class BcosConv2d(nn.Conv2d):
    def __init__(self, *args, b: float = 2.0, **kwargs):
        kwargs["bias"] = False
        super().__init__(*args, **kwargs)
        self.b = b
        assert self.dilation == (1, 1), "Dilation > 1 is not supported."
        self.detach = False

    def calc_patch_norms(self, in_tensor: Tensor) -> Tensor:
        squares = in_tensor**2
        norms = (
            squares.sum(1, keepdim=True)
            if self.groups == 1
            else squares.unflatten(
                1, (self.groups, self.in_channels // self.groups)
            ).sum(2)
        )

        norms = (
            F.avg_pool2d(
                norms,
                self.kernel_size,
                padding=self.padding,
                stride=self.stride,
                divisor_override=1,  # sum, not avg
            )
            + 1e-6  # stabilizing term
        ).sqrt_()

        if self.groups > 1:
            norms = torch.repeat_interleave(
                norms, repeats=self.out_channels // self.groups, dim=1
            )

        return norms

    def set_explanation_mode(self, on: bool):
        self.detach = on

    def forward(self, in_tensor: Tensor) -> Tensor:
        # this is better, as it's from torch + it has a stabilizing term (eps)
        normed_weights = F.normalize(self.weight, dim=(1, 2, 3))
        out = self._conv_forward(in_tensor, normed_weights, self.bias)

        if self.b == 1:
            return out

        norms = self.calc_patch_norms(in_tensor)

        maybe_detached_out = out
        if self.detach:
            maybe_detached_out = out.detach()
            norms = norms.detach()

        dynamic_scaling = (maybe_detached_out / norms).abs()
        if self.b != 2:
            dynamic_scaling = (dynamic_scaling + 1e-6).pow_(self.b - 1)

        return dynamic_scaling * out

    # for compatibility with weights
    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "linear.weight" in state_dict:
            state_dict[prefix + "weight"] = state_dict.pop(prefix + "linear.weight")
        if prefix + "linear.bias" in state_dict:
            state_dict[prefix + "bias"] = state_dict.pop(prefix + "linear.bias")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class BatchNorm2dUncenteredNoBias(nn.BatchNorm2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bias = None
        self.detach = False

    def set_explanation_mode(self, on: bool):
        self.detach = on

    def forward(self, in_tensor: Tensor) -> Tensor:
        if self.training:
            x = in_tensor.detach() if self.detach else in_tensor
            var = x.var(dim=(0, 2, 3), unbiased=False)

            if self.running_var is not None:
                self.running_var.copy_(
                    (1 - self.momentum) * self.running_var
                    + self.momentum * var.detach()
                )
        else:  # evaluation mode
            var = self.running_var

        # might be slightly faster as it avoids division
        rstd = (var + self.eps).rsqrt()[None, ..., None, None]

        result = in_tensor * rstd

        if self.weight is not None:
            result = self.weight[None, ..., None, None] * result
        if self.bias is not None:
            result = result + self.bias[None, ..., None, None]

        return result


def conv1x1(
    in_planes: int,
    out_planes: int,
    stride: int = 1,
):
    """1x1 convolution"""
    return BcosConv2d(
        in_planes,
        out_planes,
        kernel_size=1,
        stride=stride,
        bias=False,
    )


def conv3x3(
    in_planes: int,
    out_planes: int,
    stride: int = 1,
    padding: int = 0,
):
    """3x3 convolution. BagNet wiring uses padding=0 everywhere."""
    return BcosConv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=padding,
        bias=False,
    )


class Bottleneck(nn.Module):
    """B-cos bottleneck with BagNet-33 wiring.

    conv2 is a 3x3 with padding=0 (shrinks the map by 2 px) only in the
    blocks BagNet designates; all other blocks use a 1x1 middle conv
    (no shrink). The residual crop handles the 3x3 blocks' size mismatch
    and is a no-op for 1x1 blocks.
    """

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        kernel_size: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = BatchNorm2dUncenteredNoBias(planes)
        if kernel_size == 3:
            self.conv2 = conv3x3(planes, planes, stride, padding=0)
        else:
            self.conv2 = conv1x1(planes, planes, stride)
        self.bn2 = BatchNorm2dUncenteredNoBias(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = BatchNorm2dUncenteredNoBias(planes * self.expansion)
        self.downsample = downsample
        self.stride = stride
        self.kernel_size = kernel_size

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        if identity.shape[-2:] != out.shape[-2:]:
            diff = identity.size(-1) - out.size(-1)
            identity = identity[:, :, :-diff, :-diff]
        out += identity
        return out


class BcosBagNet(nn.Module):
    """BagNet-33 wiring built from B-cos layers.

    - Stem: 1x1 conv then 3x3 conv, both stride 1, padding 0 (BagNet stem).
      No pooling. No ReLU (B-cos removes it everywhere).
    - Stage strides [2, 2, 2, 1]: stage 4 keeps resolution, so the final map
      stays large (60x60 at 512x512 input).
    - Classifier: B-cos 1x1 conv applied per position, then global average
      pool, i.e. a vote over all 33x33 patches, plus the B-cos logit bias.

    Only the first block of each stage has a 3x3 middle conv (padding=0);
    the remaining blocks use 1x1, exactly as BagNet's kernel3 count
    dictates. This keeps the receptive field at 33x33 pixels.
    """

    def __init__(
        self,
        num_classes: int = 5,
        in_chans: int = 6,
        inplanes: int = 64,
        layers: tuple = (3, 4, 6, 3),
        strides: tuple = (2, 2, 2, 1),
        logit_bias: Optional[float] = None,
    ):
        super().__init__()
        self.inplanes = inplanes
        self.strides = strides

        self.conv1 = conv1x1(in_chans, self.inplanes)
        self.conv2 = conv3x3(self.inplanes, self.inplanes, stride=1, padding=0)
        self.bn1 = BatchNorm2dUncenteredNoBias(self.inplanes)

        self.layer1 = self._make_layer(strides[0], layers[0])
        self.layer2 = self._make_layer(strides[1], layers[1], inplanes * 2)
        self.layer3 = self._make_layer(strides[2], layers[2], inplanes * 4)
        self.layer4 = self._make_layer(strides[3], layers[3], inplanes * 8)

        self.num_features = inplanes * 8 * Bottleneck.expansion
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.num_classes = num_classes
        self.fc = BcosConv2d(
            self.num_features,
            self.num_classes,
            kernel_size=1,
        )
        self.logit_bias = (
            logit_bias
            if logit_bias is not None
            else math.log(1 / (self.num_classes - 1))
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_layer(
        self,
        stride: int,
        blocks: int,
        planes: Optional[int] = None,
        kernel3: int = 1,
    ) -> nn.Sequential:
        """kernel3 follows BagNet's semantics: a count of how many blocks
        at the start of the stage use a 3x3 middle conv (bagnet33 uses 1).
        """
        if planes is None:
            planes = self.inplanes
        downsample = None
        if stride != 1 or self.inplanes != planes * Bottleneck.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * Bottleneck.expansion, stride),
                BatchNorm2dUncenteredNoBias(planes * Bottleneck.expansion),
            )

        kernel = 3 if kernel3 > 0 else 1
        layers = [Bottleneck(self.inplanes, planes, stride, downsample, kernel)]
        self.inplanes = planes * Bottleneck.expansion
        for i in range(1, blocks):
            kernel = 3 if kernel3 > i else 1
            layers.append(Bottleneck(self.inplanes, planes, kernel_size=kernel))
        return nn.Sequential(*layers)

    def forward_features(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.bn1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        x = self.forward_features(x)
        x = self.fc(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = x + self.logit_bias
        return x

    @contextlib.contextmanager
    def explanation_mode(self):
        for m in self.modules():
            if hasattr(m, "set_explanation_mode"):
                m.set_explanation_mode(True)
        try:
            yield
        finally:
            for m in self.modules():
                if hasattr(m, "set_explanation_mode"):
                    m.set_explanation_mode(False)


def bcos_bagnet33(num_classes: int = 5, in_chans: int = 6, **kwargs) -> BcosBagNet:
    """B-cos BagNet-33: ResNet-50 depth, 33x33 receptive field, 5 classes."""
    return BcosBagNet(num_classes=num_classes, in_chans=in_chans, **kwargs)

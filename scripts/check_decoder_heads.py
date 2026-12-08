#!/usr/bin/env python3
"""Day-1 head check: are SegRDNet's decoder classification heads already 1x1 convs?

Prints the classification head of every decoder stage, then rebuilds an
equivalent plain ``nn.Conv2d(k=1)`` with the same weights for each one and
compares outputs on a random input. A max difference near 1e-6 means the head
is already a 1x1 convolution, so SoftCAM's replacement changes nothing
architecturally and the real difference is the training penalty (ElasticNet).

Run from anywhere:
    python scripts/check_decoder_heads.py

No dataset, GPU, or pretrained download is required: the model is built with
``pretrained=False`` and fed random tensors.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
CHEN_ROOT = ROOT / "third_party" / "chen_unet"
sys.path.insert(0, str(CHEN_ROOT))

from models import model_segrdnet as model_module  # noqa: E402
from models.model_segrdnet import SegRDNet  # noqa: E402

DECODER_HEADS = ("fc0", "fc1", "fc2", "fc3")
DIFF_TOLERANCE = 1e-4


def build_model(use_softcam_decoder0: bool, seed: int) -> SegRDNet:
    """Instantiate SegRDNet without timm's ImageNet download (weights are irrelevant)."""
    original_create_model = model_module.create_model

    def create_without_pretrained(*args, **kwargs):
        kwargs["pretrained"] = False
        return original_create_model(*args, **kwargs)

    model_module.create_model = create_without_pretrained
    try:
        torch.manual_seed(seed)
        return SegRDNet(
            embedding_dim=1024,
            num_classes=6,
            use_softcam_decoder0=use_softcam_decoder0,
        )
    finally:
        model_module.create_model = original_create_model


def describe_head(module: nn.Module) -> str:
    if isinstance(module, nn.Conv2d):
        groups = f", groups={module.groups}" if module.groups != 1 else ""
        bias = "with bias" if module.bias is not None else "without bias"
        return (
            f"Conv2d(in={module.in_channels}, out={module.out_channels}, "
            f"kernel={module.kernel_size[0]}x{module.kernel_size[1]}, "
            f"stride={module.stride[0]}, padding={module.padding[0]}{groups}, {bias})"
        )
    return repr(module)


def capture_stage_inputs_and_maps(model: SegRDNet, x: torch.Tensor):
    """Forward once; capture each decoder head's input tensor and output map."""
    stage_inputs: dict[str, torch.Tensor] = {}
    maps: dict[str, torch.Tensor] = {}

    def wrap(name: str, module: nn.Module):
        def hook(_mod, inputs, output):
            stage_inputs[name] = inputs[0].detach()
            maps[name] = output.detach()
        return module.register_forward_hook(hook)

    handles = [wrap(name, getattr(model, name)) for name in DECODER_HEADS]
    try:
        with torch.no_grad():
            model(x, eval_mode=False)
    finally:
        for handle in handles:
            handle.remove()
    return stage_inputs, maps


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cpu")
    x = torch.randn(args.batch_size, 3, args.img_size, args.img_size, generator=torch.Generator().manual_seed(args.seed))

    print("=" * 72)
    print("DAY-1 HEAD CHECK: SegRDNet decoder classification heads")
    print("=" * 72)

    model = build_model(use_softcam_decoder0=False, seed=args.seed)
    model.to(device).eval()

    print("\n1) Classification head of each decoder stage (as defined in the code):")
    print(f"   encoder classifier head  model.head.fc : {describe_head(model.head.fc)}")
    for name in DECODER_HEADS:
        print(f"   decoder stage {name:<22}: {describe_head(getattr(model, name))}")

    print("\n2) Evidence-map spatial sizes on a random "
          f"{args.img_size}x{args.img_size} input (pre-LSE per-class scores):")
    stage_inputs, maps = capture_stage_inputs_and_maps(model, x)
    for name in DECODER_HEADS:
        shape = tuple(maps[name].shape)
        print(f"   {name} map: {shape}")
    print(f"   (the encoder's own classifier head model.head.fc is not part of the "
          f"decoder forward path - SegRDNet.forward never calls it)")

    print("\n3) Equivalence test: plain 1x1 conv rebuilt from each head's own weights,")
    print("   same input, same weights -> max |output difference| per head:")
    worst = 0.0
    for name in DECODER_HEADS:
        head = getattr(model, name)
        equivalent = nn.Conv2d(
            head.in_channels, head.out_channels, kernel_size=1,
            stride=head.stride, padding=head.padding, bias=head.bias is not None,
        )
        equivalent.weight.data.copy_(head.weight.data)
        if head.bias is not None:
            equivalent.bias.data.copy_(head.bias.data)
        with torch.no_grad():
            rebuilt = equivalent(stage_inputs[name])
        diff = max_abs_diff(rebuilt, maps[name])
        worst = max(worst, diff)
        print(f"   {name}: max diff = {diff:.3e}")

    print("\n4) SoftCAM evidence head vs the existing fc0 head (mode 'a'):")
    softcam_model = build_model(use_softcam_decoder0=True, seed=args.seed)
    softcam_model.to(device).eval()
    softcam_head = softcam_model.softcam_decoder0  # SoftCAMHead over ch_list[0]
    print(f"   SoftCAM replacement head: classifier = {describe_head(softcam_head.classifier)}")
    softcam_head.classifier.load_state_dict(model.fc0.state_dict())
    # mode 'a' replaces fc0 in the forward path, so feed the SAME decoder-0
    # input captured from the plain model to both module types.
    with torch.no_grad():
        _, softcam_maps = softcam_head(stage_inputs["fc0"])
    diff = max_abs_diff(softcam_maps, maps["fc0"])
    worst = max(worst, diff)
    print(f"   SoftCAM classifier vs fc0 on the same decoder-0 input: max diff = {diff:.3e}")

    verdict = worst < DIFF_TOLERANCE
    print("\n" + "=" * 72)
    print(f"Worst max difference across all heads: {worst:.3e} (tolerance {DIFF_TOLERANCE:.0e})")
    print(f"VERDICT: {'YES' if verdict else 'NO'} - "
          + ("every classification head already behaves as a 1x1 convolution; "
             "SoftCAM's replacement changes nothing architecturally and the real "
             "difference is the training penalty (ElasticNet)."
             if verdict else
             "at least one head is NOT equivalent to a plain 1x1 conv - inspect above."))
    print("=" * 72)
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Analytic FP32 roofline for actual convolution layers of MobileNetV3."""
import csv
import math
from pathlib import Path

import timm
import torch
from torch import nn
from thop import profile

model = timm.create_model("mobilenetv3_small_100", pretrained=False)
model.reset_classifier(0)
model.eval()
records = []


def make_hook(name):
    def hook(layer, inputs, output):
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            input_elements = inputs[0].numel()
            output_elements = output.numel()
            weights = layer.weight.numel()
            if isinstance(layer, nn.Conv2d):
                macs = output_elements * (layer.in_channels // layer.groups) * math.prod(layer.kernel_size)
                kind = "depthwise" if layer.groups == layer.in_channels and layer.groups > 1 else (
                    "pointwise" if layer.kernel_size == (1, 1) else "standard")
            else:
                macs = output_elements * layer.in_features
                kind = "linear"
            records.append(dict(name=name, kind=kind, input_shape=tuple(inputs[0].shape),
                                output_shape=tuple(output.shape), input_elements=input_elements,
                                output_elements=output_elements, weights=weights, macs=macs))
    return hook


handles = [layer.register_forward_hook(make_hook(name)) for name, layer in model.named_modules()
           if isinstance(layer, (nn.Conv2d, nn.Linear))]
with torch.inference_mode():
    model(torch.zeros(1, 3, 224, 224))
for handle in handles:
    handle.remove()
with torch.inference_mode():
    thop_ops, thop_params = profile(model, inputs=(torch.zeros(1, 3, 224, 224),), verbose=False)
macs = sum(row["macs"] for row in records)
print(f"THOP_ops={thop_ops:.0f} THOP_params={thop_params:.0f}")
print(f"conv_linear_MACs={macs} conv_linear_FLOPs={2*macs} (bias/other ops omitted)")

selected = [records[0]]
for kind in ("depthwise", "pointwise"):
    selected.append(max((x for x in records if x["kind"] == kind), key=lambda x: x["macs"]))

target = Path(__file__).parent / "report/roofline.csv"
target.parent.mkdir(parents=True, exist_ok=True)
with target.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["layer", "kind", "input_shape_B1", "output_shape_B1", "batch", "FLOP", "bytes", "FLOP_per_byte", "A10_limit"])
    for row in selected:
        for batch in (4, 32, 128, 512):
            flops = 2 * batch * row["macs"]
            traffic = 4 * (batch * row["input_elements"] + row["weights"] + batch * row["output_elements"])
            intensity = flops / traffic
            result = [row["name"], row["kind"], str(row["input_shape"]), str(row["output_shape"]), batch,
                      flops, traffic, f"{intensity:.3f}", "compute" if intensity > 52.0 else "memory"]
            writer.writerow(result)
            print(*result, sep=" | ")

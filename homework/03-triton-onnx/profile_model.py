from importlib.metadata import version

import timm
import torch
from thop import profile
from thop.vision.basic_hooks import zero_ops
from torch import nn

model = timm.create_model("mobilenetv3_small_100.lamb_in1k", num_classes=0).eval()
pixels = torch.zeros(1, 3, 224, 224)

skip = {
    type(layer): zero_ops
    for layer in model.modules()
    if isinstance(layer, (nn.BatchNorm2d, nn.AdaptiveAvgPool2d))
}
macs, _ = profile(model, inputs=(pixels,), custom_ops=skip, verbose=False)
print("ultralytics-thop", version("ultralytics-thop"))
print(f"MAC: {macs:.0f}, FLOP: {2 * macs:.0f}")

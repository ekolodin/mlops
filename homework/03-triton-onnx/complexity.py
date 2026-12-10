import torch
import timm
from thop import profile

model = timm.create_model(
    "mobilenetv3_small_100.lamb_in1k",
    pretrained=True,
    num_classes=0
).eval()

x = torch.rand(1, 3, 224, 224)

ops, params = profile(model, inputs=(x,))

print("Operations:", ops)
print("THOP parameters:", params)
print("Actual parameters:", sum(p.numel() for p in model.parameters()))

layers = []

def hook(m, x, y):
    layers.append((m, x[0].numel(), y.numel()))

handles = [
    m.register_forward_hook(hook)
    for m in model.modules()
    if isinstance(m, torch.nn.Conv2d)
]

with torch.inference_mode():
    model(x)

for h in handles:
    h.remove()

macs = sum(o * m.weight[0].numel() for m, i, o in layers)
print("Estimated FLOP:", int(ops + macs))

selected = {
    "Standard": layers[0],
    "Depthwise": next(l for l in layers if l[0].groups > 1),
    "Pointwise": next(l for l in reversed(layers)
                      if l[0].kernel_size == (1, 1))
}

for name, (m, i, o) in selected.items():
    weights = sum(p.numel() for p in m.parameters())

    for b in [4, 32, 128, 512]:
        flops = 2 * b * o * m.weight[0].numel()
        traffic = 4 * (b * i + weights + b * o)
        ai = flops / traffic
        bound = "compute" if ai > 52 else "memory"

        print(name, b, flops, traffic, round(ai, 2), bound)
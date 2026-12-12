import timm
import torch
from thop import profile

A10_FLOPS = 31.2e12
A10_BANDWIDTH = 600e9
THRESHOLD = A10_FLOPS / A10_BANDWIDTH

LAYERS = [
    # name, C_in, H_in, C_out, H_out, kernel, groups, bias
    ("conv_stem 3x3 s2: 3x224x224 -> 16x112x112", 3, 224, 16, 112, 3, 1, 0),
    ("blocks.1.0.conv_pw 1x1: 16x56x56 -> 72x56x56", 16, 56, 72, 56, 1, 1, 0),
    ("blocks.1.0.conv_dw 3x3 s2 dw: 72x56x56 -> 72x28x28", 72, 56, 72, 28, 3, 72, 0),
    ("conv_head 1x1 (linear): 576 -> 1024", 576, 1, 1024, 1, 1, 1, 1),
]


def conv_cost(batch, c_in, h_in, c_out, h_out, kernel, groups, bias):
    weights = c_out * (c_in // groups) * kernel * kernel
    flop = 2 * batch * c_out * h_out * h_out * (c_in // groups) * kernel * kernel
    elements = batch * c_in * h_in * h_in + weights + bias * c_out + batch * c_out * h_out * h_out
    return flop, 4 * elements


def main():
    model = timm.create_model("mobilenetv3_small_100", num_classes=0).eval()
    macs, params = profile(model, inputs=(torch.randn(1, 3, 224, 224),))
    print(f"THOP, вход [1, 3, 224, 224]: MAC = {macs:.4e}, FLOP = {2 * macs:.4e}, параметров = {params:.4e}")
    print(f"Порог A10: {THRESHOLD:.1f} FLOP/байт")

    print("| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |")
    print("|---|---:|---:|---:|---:|---|")
    for name, *shape in LAYERS:
        for batch in (4, 32, 128, 512):
            flop, traffic = conv_cost(batch, *shape)
            intensity = flop / traffic
            bound = "вычисления" if intensity > THRESHOLD else "память"
            print(f"| {name} | {batch} | {flop:.3e} | {traffic:.3e} | {intensity:.1f} | {bound} |")


if __name__ == "__main__":
    main()

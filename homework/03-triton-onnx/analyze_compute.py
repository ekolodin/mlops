"""Оценка FLOPs через THOP (B=1) и Roofline-таблица для NVIDIA A10."""

import timm
import torch
from thop import profile

MODEL_ID = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"

# NVIDIA A10 FP32 (без Tensor Cores): 31.2 TFLOPS / 600 GB/s = 52.0 FLOP/байт
A10_RIDGE = 31.2e12 / 600e9


def conv2d_stats(B, c_in, h_in, w_in, c_out, h_out, w_out, k, groups=1, bias=False):
    flops = 2 * B * c_out * h_out * w_out * (c_in // groups) * k * k
    in_elems = B * c_in * h_in * w_in
    w_elems = c_out * (c_in // groups) * k * k + (c_out if bias else 0)
    out_elems = B * c_out * h_out * w_out
    traffic = 4 * (in_elems + w_elems + out_elems)
    return flops, traffic


def main():
    model = timm.create_model(
        f"hf-hub:{MODEL_ID}@{REVISION}",
        pretrained=True,
        num_classes=0,
    ).eval()

    x = torch.randn(1, 3, 224, 224)
    macs, params = profile(model, inputs=(x,), verbose=False)
    print(f"THOP (B=1, input=(1, 3, 224, 224)):")
    print(f"  MACs   = {macs:,.0f}")
    print(f"  FLOPs  = {2 * macs:,.0f} (1 MAC = 2 FLOP)")
    print(f"  Params = {params:,.0f}\n")

    # 3 характерных типа слоёв MobileNetV3 Small:
    # 1) Stem Conv2d 3x3 (обычная свёртка)
    # 2) Depthwise Conv2d 5x5 в глубоком блоке (groups=c_in)
    # 3) Pointwise Conv2d 1x1 (conv_head: 576 -> 1024 на 1x1, эквивалент Linear)
    layers = [
        ("Conv2d 3x3 stem (3->16, 224->112)", dict(c_in=3, h_in=224, w_in=224, c_out=16, h_out=112, w_out=112, k=3, groups=1)),
        ("Depthwise Conv2d 5x5 (288->288, 7x7)", dict(c_in=288, h_in=7, w_in=7, c_out=288, h_out=7, w_out=7, k=5, groups=288)),
        ("Pointwise 1x1 / Linear (576->1024, 1x1)", dict(c_in=576, h_in=1, w_in=1, c_out=1024, h_out=1, w_out=1, k=1, groups=1, bias=True)),
    ]

    print("| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |")
    print("|---|---:|---:|---:|---:|---|")
    for name, cfg in layers:
        for B in (4, 32, 128, 512):
            flops, traffic = conv2d_stats(B, **cfg)
            ai = flops / traffic
            bound = "Память" if ai < A10_RIDGE else "Вычисления"
            print(f"| {name} | {B} | {flops:,} | {traffic:,} | {ai:.2f} | {bound} |")


if __name__ == "__main__":
    main()
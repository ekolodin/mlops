"""FLOP энкодера через THOP при B=1 и Roofline для основных типов слоёв на A10."""

import timm
import torch
from thop import profile

from export import ARCH, Embedder

BYTES = 4  # FP32
A10_FLOPS = 31.2e12  # FP32 без Tensor Cores, даташит A10
A10_BANDWIDTH = 600e9  # байт/с, GDDR6
RIDGE = A10_FLOPS / A10_BANDWIDTH
BATCHES = (4, 32, 128, 512)
LAYERS = {
    "backbone.conv_stem": "обычная свёртка 3×3",
    "backbone.blocks.2.1.conv_dw": "depthwise 5×5",
    "backbone.blocks.4.1.conv_pw": "pointwise 1×1",
    "backbone.conv_head": "conv_head 1×1 на 1×1 (= GEMM)",
}


def thop_report(model):
    """MAC по THOP и разбивка по типам модулей; FLOP = 2 × MAC для свёрток и Linear."""
    x = torch.randn(1, 3, 224, 224)
    macs, params, layers = profile(model, inputs=(x,), verbose=False, ret_layer_info=True, report_missing=True)
    by_type = {}

    def walk(module, info):
        for name, (ops, _, children) in info.items():
            child = module.get_submodule(name)
            # Свои операции модуля: у BatchNormAct2d есть дети act/drop с нулём.
            own = ops - sum(c[0] for c in children.values())
            if own:
                key = type(child).__name__
                if isinstance(child, torch.nn.Conv2d):
                    key = "Conv2d depthwise" if child.groups == child.in_channels > 1 else "Conv2d"
                by_type[key] = by_type.get(key, 0) + own
            walk(child, children)

    walk(model, layers)
    print(f"THOP, вход [1, 3, 224, 224]: {macs / 1e6:.2f} M ops, параметров {params / 1e6:.3f} M")
    for key, ops in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print(f"  {key}: {ops / 1e6:.2f} M")
    gemm = sum(ops for key, ops in by_type.items() if key.startswith("Conv2d") or key == "Linear")
    print(f"Свёртки + Linear: {gemm / 1e6:.2f} M MAC = {2 * gemm / 1e6:.1f} M FLOP")


def conv_shapes(model):
    """Формы входа и выхода выбранных слоёв при B=1."""
    shapes = {}
    hooks = [
        model.get_submodule(name).register_forward_hook(
            lambda m, i, o, name=name: shapes.__setitem__(name, (m, i[0].shape, o.shape))
        )
        for name in LAYERS
    ]
    with torch.no_grad():
        model(torch.randn(1, 3, 224, 224))
    for hook in hooks:
        hook.remove()
    return shapes


def conv_cost(conv, in_shape, out_shape, batch):
    """FLOP = 2·B·Cout·Hout·Wout·(Cin/g)·k²; трафик = 4·(вход + веса + bias + выход)."""
    _, c_in, h_in, w_in = in_shape
    _, c_out, h_out, w_out = out_shape
    kh, kw = conv.kernel_size
    per_out = (c_in // conv.groups) * kh * kw
    flop = 2 * batch * c_out * h_out * w_out * per_out
    weights = c_out * per_out + (c_out if conv.bias is not None else 0)
    traffic = BYTES * (batch * c_in * h_in * w_in + weights + batch * c_out * h_out * w_out)
    return flop, traffic


def roofline(model):
    """Таблица для отчёта в формате Markdown."""
    print(f"\nПорог A10: {A10_FLOPS / 1e12:.1f} TFLOP/s / {A10_BANDWIDTH / 1e9:.0f} GB/s = {RIDGE:.1f} FLOP/байт\n")
    print("| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |")
    print("|---|---:|---:|---:|---:|---|")
    for name, (conv, in_shape, out_shape) in conv_shapes(model).items():
        kh, kw = conv.kernel_size
        title = (
            f"{LAYERS[name]}: `{name.removeprefix('backbone.')}`, "
            f"[B,{in_shape[1]},{in_shape[2]},{in_shape[3]}] → [B,{out_shape[1]},{out_shape[2]},{out_shape[3]}], "
            f"k={kh}, s={conv.stride[0]}, g={conv.groups}"
        )
        for batch in BATCHES:
            flop, traffic = conv_cost(conv, in_shape, out_shape, batch)
            intensity = flop / traffic
            bound = "вычисления" if intensity > RIDGE else "память"
            print(f"| {title} | {batch} | {flop:.3e} | {traffic:.3e} | {intensity:.1f} | {bound} |")
            title = "″"


def main():
    model = Embedder(timm.create_model(ARCH)).eval()
    thop_report(model)
    roofline(model)


if __name__ == "__main__":
    main()

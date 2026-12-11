"""Профиль одного изображения и аналитическая таблица для отчёта."""
from math import prod

import timm
import torch
from thop import profile

MODEL = "mobilenetv3_small_100.lamb_in1k"
LAYERS = ("conv_stem", "blocks.0.0.conv_dw", "blocks.0.0.conv_pw", "global_pool", "conv_head")
A10_THRESHOLD = 31.2e12 / 600e9


def main():
    # Формы и число операций определяются архитектурой независимо от значений весов.
    model = timm.create_model(MODEL, pretrained=False, num_classes=0).eval()
    x = torch.zeros(1, *model.pretrained_cfg["input_size"])
    shapes = {}

    def record(module, inputs, output):
        shapes[module] = (tuple(inputs[0].shape[1:]), tuple(output.shape[1:]))

    handles = [model.get_submodule(name).register_forward_hook(record) for name in LAYERS]
    with torch.no_grad():
        raw, _, tree = profile(model, inputs=(x,), verbose=False, ret_layer_info=True)
    for handle in handles:
        handle.remove()

    def conv_macs(nodes, parent):
        total = 0
        for name, (ops, _, children) in nodes.items():
            module = parent.get_submodule(name)
            if isinstance(module, torch.nn.Conv2d):
                total += int(ops)
            else:
                total += conv_macs(children, module)
        return total

    macs = conv_macs(tree, model)
    print(f"THOP при {list(x.shape)}: {macs:,} MAC свёрток и {int(raw)-macs:,} прочих операций.")
    print(f"Итого {int(raw)+macs:,} FLOP.")
    print()
    print("| Слой и формы на объект (C,H,W) | B | FLOP | Байт | FLOP/байт | Ограничение A10 |")
    print("|---|---:|---:|---:|---:|---|")
    for name in LAYERS:
        module = model.get_submodule(name)
        src, dst = shapes[module]
        weights = 0
        flops = prod(src)  # global average pooling
        if isinstance(module, torch.nn.Conv2d):
            weights = module.weight.numel()
            flops = 2 * prod(dst) * module.weight[0].numel()
            if module.bias is not None:
                weights += module.bias.numel()
                flops += prod(dst)
        for batch in (4, 32, 128, 512):
            ops = batch * flops
            traffic = 4 * (batch * (prod(src) + prod(dst)) + weights)
            intensity = ops / traffic
            limit = "память" if intensity < A10_THRESHOLD else "вычисления"
            print(f"| {name} {src} → {dst} | {batch} | {ops} | {traffic} | {intensity:.3f} | {limit} |")


if __name__ == "__main__":
    main()

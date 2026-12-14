"""Профилирование MobileNetV3 при B=1 и расчёт Roofline для выбранных слоёв."""

from collections import Counter
from math import prod

import torch
from thop import profile
from torch import nn

from export import PIXEL_SHAPE, load_encoder

LAYERS = ("conv_stem", "blocks.0.0.conv_dw", "conv_head", "bn1", "global_pool.pool")
BATCH_SIZES = (4, 32, 128, 512)
A10_FP32_FLOPS_PER_BYTE = 31.2e12 / 600e9


def count_by_type(model, details):
    counts = Counter()
    for name, (operations, _, children) in details.items():
        module = model.get_submodule(name)
        own_operations = operations - sum(child[0] for child in children.values())
        if own_operations:
            counts[type(module).__name__] += int(own_operations)
        counts.update(count_by_type(module, children))
    return counts


def layer_cost(module, input_shape, output_shape):
    """Возвращает FLOP на объект и число хранимых коэффициентов FP32."""
    output_elements = prod(output_shape)
    if isinstance(module, nn.Conv2d):
        flops = 2 * output_elements * prod(module.weight.shape[1:])
        weights = module.weight.numel()
        if module.bias is not None:
            flops += output_elements
            weights += module.bias.numel()
        return flops, weights
    if isinstance(module, nn.BatchNorm2d):
        # В eval нормализация сводится к заранее вычисленным scale и shift.
        return 2 * output_elements, 2 * module.num_features
    # Global average pooling: H*W - 1 сложений и одно деление на канал.
    return prod(input_shape), 0


def main():
    torch.set_num_threads(2)
    model = load_encoder()
    example = torch.zeros(1, *PIXEL_SHAPE)
    shapes = {}

    def remember_shapes(module, args, output):
        shapes[module] = (tuple(args[0].shape[1:]), tuple(output.shape[1:]))

    layers = {name: model.get_submodule(name) for name in LAYERS}
    hooks = [layer.register_forward_hook(remember_shapes) for layer in layers.values()]
    try:
        total, params, details = profile(model, (example,), verbose=False, ret_layer_info=True)
    finally:
        for hook in hooks:
            hook.remove()

    counts = count_by_type(model, details)
    print(f"B=1, вход {tuple(example.shape)}, параметров {int(params):_}")
    print(f"THOP: {int(total):_} по счётчику, операции по типам: {dict(counts)}")
    print(f"Оценка FLOP: {int(total) + counts['Conv2d']:_}")
    print()
    print("| Слой и формы без B | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |")
    print("|---|---:|---:|---:|---:|---|")
    for name, layer in layers.items():
        input_shape, output_shape = shapes[layer]
        flops_per_item, weights = layer_cost(layer, input_shape, output_shape)
        for batch in BATCH_SIZES:
            flops = batch * flops_per_item
            traffic = 4 * (batch * (prod(input_shape) + prod(output_shape)) + weights)
            intensity = flops / traffic
            limit = "память" if intensity < A10_FP32_FLOPS_PER_BYTE else "вычисления"
            print(
                f"| `{name}` {input_shape} → {output_shape} | {batch} | "
                f"{flops:_} | {traffic:_} | {intensity:.3f} | {limit} |"
            )


if __name__ == "__main__":
    main()

import argparse
from collections import Counter
from math import prod
from pathlib import Path
from typing import NamedTuple


BATCH_SIZES = (4, 32, 128, 512)
FP32_BYTES = 4
A10_FLOPS_PER_BYTE = 31.2e12 / 600e9


class LayerCost(NamedTuple):
    layer: str
    flops_per_image: int
    activation_elements_per_image: int
    parameter_elements: int


def convolution_cost(layer, input_shape, output_shape, kernel_size, groups=1, bias=False):
    input_channels = input_shape[0]
    output_channels = output_shape[0]
    output_elements = prod(output_shape)
    weights_per_filter = (input_channels // groups) * kernel_size**2
    input_dims = "x".join(map(str, input_shape))
    output_dims = "x".join(map(str, output_shape))
    return LayerCost(
        f"{layer} {input_dims} -> {output_dims}",
        output_elements * (2 * weights_per_filter + int(bias)),
        prod(input_shape) + output_elements,
        output_channels * (weights_per_filter + int(bias)),
    )


def representative_layers():
    stem_elements = 16 * 112**2
    se_channels = 16
    reduced_channels = 8
    se_elements = se_channels * 56**2
    se_weights = 2 * se_channels * reduced_channels
    se_biases = se_channels + reduced_channels
    se_intermediates = 3 * se_channels + 2 * reduced_channels
    return (
        convolution_cost("Stem Conv 3x3", (3, 224, 224), (16, 112, 112), 3),
        LayerCost("Stem BatchNorm 16x112x112", 2 * stem_elements, 2 * stem_elements, 2 * 16),
        convolution_cost("Depthwise 3x3", (16, 112, 112), (16, 56, 56), 3, groups=16),
        LayerCost(
            "Squeeze-and-Excitation 16x56x56, 16 -> 8 -> 16",
            2 * se_elements + 2 * se_weights + se_biases + 2 * se_channels,
            3 * se_elements + 2 * se_intermediates,
            se_weights + se_biases,
        ),
        convolution_cost("Pointwise 1x1", (16, 56, 56), (16, 56, 56), 1),
        LayerCost("Global average pooling 576x7x7 -> 576x1x1", 576 * 7**2, 576 * (7**2 + 1), 0),
        convolution_cost("Head Conv 1x1", (576, 1, 1), (1024, 1, 1), 1, bias=True),
    )


def profile_encoder(weights):
    import torch
    from thop import profile

    from export import IMAGE_SIZE, load_encoder

    encoder = load_encoder(weights)
    image = torch.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.float32)
    counts = Counter()

    def count_conv(module, inputs, output):
        macs = output.numel() * module.weight[0].numel()
        bias_flops = output.numel() if module.bias is not None else 0
        counts["conv_macs"] += macs
        counts["bias_flops"] += bias_flops
        module.total_ops += 2 * macs + bias_flops

    def count_batch_norm(module, inputs, output):
        flops = 2 * output.numel()
        counts["batch_norm_flops"] += flops
        module.total_ops += flops

    def count_pool(module, inputs, output):
        flops = inputs[0].numel()
        counts["pool_flops"] += flops
        module.total_ops += flops

    custom_ops = {}
    for module in encoder.modules():
        if isinstance(module, torch.nn.Conv2d):
            custom_ops[type(module)] = count_conv
        elif isinstance(module, torch.nn.BatchNorm2d):
            custom_ops[type(module)] = count_batch_norm
        elif isinstance(module, torch.nn.AdaptiveAvgPool2d):
            custom_ops[type(module)] = count_pool

    total_flops, _ = profile(encoder, inputs=(image,), custom_ops=custom_ops, verbose=False)
    print(f"THOP FP32 input shape: {tuple(image.shape)}")
    print(f"Convolutions: {counts['conv_macs']} MAC, {2 * counts['conv_macs']} FLOP")
    print(f"Convolution bias: {counts['bias_flops']} FLOP")
    print(f"BatchNorm affine: {counts['batch_norm_flops']} FLOP")
    print(f"Global average pooling: {counts['pool_flops']} FLOP")
    print(f"Encoder total: {int(total_flops)} FLOP")


def print_roofline():
    print(f"\nA10 FP32 Roofline: {A10_FLOPS_PER_BYTE:g} FLOP/byte\n")
    print("| Layer and shapes | B | FLOP | Traffic, bytes | FLOP/byte | A10 bottleneck |")
    print("|---|---:|---:|---:|---:|---|")
    for layer in representative_layers():
        for batch in BATCH_SIZES:
            flops = batch * layer.flops_per_image
            traffic = FP32_BYTES * (batch * layer.activation_elements_per_image + layer.parameter_elements)
            intensity = flops / traffic
            bottleneck = "compute" if intensity >= A10_FLOPS_PER_BYTE else "memory"
            print(f"| {layer.layer} | {batch} | {flops} | {traffic} | {intensity:.3f} | {bottleneck} |")


def main():
    parser = argparse.ArgumentParser(description="Profile the MobileNetV3 encoder and estimate A10 arithmetic intensity.")
    parser.add_argument("--weights", type=Path, help="Use the pinned checkpoint from a local safetensors file.")
    args = parser.parse_args()
    profile_encoder(args.weights)
    print_roofline()


if __name__ == "__main__":
    main()

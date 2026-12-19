"""Manual FP32 MAC/FLOP and activation/weight traffic estimates for Conv2d."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

BYTES_PER_FP32 = 4


@dataclass(frozen=True)
class ConvCost:
    macs: int
    flops: int
    traffic_bytes: int

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / self.traffic_bytes


def conv_cost(
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    weight_shape: tuple[int, ...],
    groups: int,
    batch_size: int,
) -> ConvCost:
    """Count one FP32 read per input/weight and one write per output tensor."""
    if len(input_shape) != 4 or len(output_shape) != 4 or len(weight_shape) != 4:
        raise ValueError("Conv2d expects NCHW input/output and OIHW weights.")
    if batch_size < 1 or groups < 1:
        raise ValueError("batch_size and groups must be positive.")
    if input_shape[1] % groups or output_shape[1] % groups:
        raise ValueError("Input and output channels must be divisible by groups.")

    batch, channels_in, height_in, width_in = input_shape
    _, channels_out, height_out, width_out = output_shape
    channels_per_group, kernel_h, kernel_w = weight_shape[1:]
    if channels_per_group != channels_in // groups:
        raise ValueError("Weight shape and groups disagree about input channels.")

    macs = batch_size * height_out * width_out * channels_out * channels_per_group * kernel_h * kernel_w
    weights = prod(weight_shape)
    activations_in = batch_size * channels_in * height_in * width_in
    activations_out = batch_size * channels_out * height_out * width_out
    traffic = (weights + activations_in + activations_out) * BYTES_PER_FP32
    return ConvCost(macs=macs, flops=2 * macs, traffic_bytes=traffic)


def a10_roofline_bound(intensity: float) -> str:
    """Classify a layer against A10 FP32 peak / DRAM bandwidth."""
    ridge_point = 31.2e12 / 600e9
    return "вычисления" if intensity > ridge_point else "память"

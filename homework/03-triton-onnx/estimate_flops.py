import torch
from thop import profile
from timm.layers.norm_act import BatchNormAct2d

from export import load_encoder


def skip_layer(module, inputs, output):
    """Оставить вклад слоя равным нулю при отдельном подсчёте свёрток."""


if __name__ == "__main__":
    pixels = torch.zeros(1, 3, 224, 224)

    with torch.inference_mode():
        total_ops, _ = profile(load_encoder(), inputs=(pixels,), verbose=True)

        conv_macs, _ = profile(
            load_encoder(),
            inputs=(pixels,),
            custom_ops={
                BatchNormAct2d: skip_layer,
                torch.nn.AdaptiveAvgPool2d: skip_layer,
            },
            verbose=False,
        )

    conv_flops = 2 * conv_macs
    other_ops = total_ops - conv_macs

    print(f"Исходная оценка THOP: {total_ops:,.0f}")
    print(f"MAC свёрток: {conv_macs:,.0f}")
    print(f"FLOP свёрток: {conv_flops:,.0f}")
    print(f"FLOP по всем учтённым операциям: {conv_flops + other_ops:,.0f}")

    layer_shapes = [
        ("conv_stem", (3, 224, 224), (16, 112, 112)),
        ("blocks.0.0.conv_dw", (16, 112, 112), (16, 56, 56)),
        ("blocks.0.0.se.conv_reduce", (16, 1, 1), (8, 1, 1)),
    ]

    model = load_encoder()
    print("\nСлой | B | FLOP | Трафик, байт | FLOP/байт")

    for name, input_shape, output_shape in layer_shapes:
        layer = model.get_submodule(name)
        in_channels, in_height, in_width = input_shape
        out_channels, out_height, out_width = output_shape

        macs_per_output = layer.weight[0].numel()
        weight_elements = layer.weight.numel()
        if layer.bias is not None:
            weight_elements += layer.bias.numel()

        for batch_size in (4, 32, 128, 512):
            input_elements = batch_size * in_channels * in_height * in_width
            output_elements = batch_size * out_channels * out_height * out_width

            flops = 2 * macs_per_output * output_elements
            traffic_bytes = 4 * (input_elements + weight_elements + output_elements)
            intensity = flops / traffic_bytes

            print(f"{name} | {batch_size} | {flops} | {traffic_bytes} | {intensity:.2f}")
"""Count encoder matrix operations and print a theoretical FP32 roofline table."""
from thop import profile
from thop.vision.basic_hooks import zero_ops
from torch import nn

from export import LENGTH, SentenceEncoder, sample

A10_FLOP_PER_BYTE = 31.2e12 / 600e9


def costs(batch, hidden, ff, heads):
    tokens = batch * LENGTH
    x = tokens * hidden
    scores = batch * heads * LENGTH**2
    wide = tokens * ff
    square_weights = hidden**2
    ff_weights = hidden * ff
    # Return FLOP counts and traffic in FP32 elements, before multiplying by 4.
    return [
        ("Q, K, V", 6 * tokens * square_weights, 3 * (2*x + square_weights)),
        ("QKᵀ", 2 * LENGTH*x, 2*x + scores),
        ("Softmax", 5 * scores, 2 * scores),
        ("AV", 2 * LENGTH*x, scores + 2*x),
        ("O", 2 * tokens * square_weights, 2*x + square_weights),
        ("FFN ↑", 2 * tokens * ff_weights, x + ff_weights + wide),
        ("FFN ↓", 2 * tokens * ff_weights, wide + ff_weights + x),
    ]


def main():
    encoder = SentenceEncoder().eval()
    config = encoder.bert.config
    hidden, ff, heads = config.hidden_size, config.intermediate_size, config.num_attention_heads
    layers = config.num_hidden_layers
    # Limit THOP to MACs of Linear layers. Count the two functional attention matmuls separately.
    macs, _ = profile(encoder, inputs=sample(1), custom_ops={nn.LayerNorm: zero_ops}, verbose=False)
    expected = layers * LENGTH * (4 * hidden**2 + 2 * hidden * ff)
    assert int(macs) == expected, (macs, expected)
    attention_macs = layers * 2 * LENGTH**2 * hidden
    print(f"THOP Linear: {int(macs)} MAC, {int(2*macs)} FLOP")
    print(f"Attention matmuls: {attention_macs} MAC; total matrix FLOP: {int(2*(macs + attention_macs))}")
    print("| Операция | B | FLOP | Байт | FLOP/байт | Предел A10 |")
    print("|---|---:|---:|---:|---:|---|")
    for batch in (4, 32, 128, 512):
        for label, flops, elements in costs(batch, hidden, ff, heads):
            traffic = 4 * elements
            intensity = flops / traffic
            bound = "память" if intensity < A10_FLOP_PER_BYTE else "вычисления"
            print(f"| {label} | {batch} | {flops} | {traffic} | {intensity:.2f} | {bound} |")


if __name__ == "__main__":
    main()

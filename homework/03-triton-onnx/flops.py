"""FLOP энкодера через THOP и теоретическая оценка Roofline одного блока MiniLM на A10."""

import torch
from thop import profile

from export import load

L = 128  # длина последовательности для оценок: дополнение по умолчанию в tokenizer.json
D, HEADS, FFN = 384, 12, 1536
DH = D // HEADS
BYTES = 4  # FP32
A10_FLOPS = 31.2e12  # FP32 без Tensor Cores, спецификация A10
A10_BANDWIDTH = 600e9  # байт/с
RIDGE = A10_FLOPS / A10_BANDWIDTH


def linear(b, n_in, n_out):
    """y = xW + b: читаем x, W, смещение, пишем y."""
    flop = 2 * b * L * n_in * n_out
    traffic = BYTES * (b * L * n_in + n_in * n_out + n_out + b * L * n_out)
    return flop, traffic


def scores(b):
    """S = Q K^T по всем головам: читаем Q и K, пишем S [B, H, L, L]."""
    return 2 * b * HEADS * L * L * DH, BYTES * (2 * b * L * D + b * HEADS * L * L)


def softmax(b):
    """~5 FLOP на элемент (максимум, вычитание, exp, сумма, деление): читаем и пишем [B, H, L, L]."""
    n = b * HEADS * L * L
    return 5 * n, BYTES * 2 * n


def context(b):
    """O = P V: читаем P [B, H, L, L] и V, пишем O [B, L, D]."""
    return 2 * b * HEADS * L * L * DH, BYTES * (b * HEADS * L * L + 2 * b * L * D)


def add_norm(b):
    """Остаток + LayerNorm, ~10 FLOP на элемент: читаем два входа и γ, β, пишем выход."""
    n = b * L * D
    return 10 * n, BYTES * (3 * n + 2 * D)


def gelu(b):
    """GELU, ~8 FLOP на элемент: читаем и пишем [B, L, FFN]."""
    n = b * L * FFN
    return 8 * n, BYTES * 2 * n


BLOCK = [
    ("Linear QKV 384→1152", lambda b: linear(b, D, 3 * D)),
    ("QKᵀ, 12×[L,32]·[32,L]", scores),
    ("Softmax [B,12,L,L]", softmax),
    ("PV, 12×[L,L]·[L,32]", context),
    ("Linear out 384→384", lambda b: linear(b, D, D)),
    ("Add + LayerNorm", add_norm),
    ("Linear FFN 384→1536", lambda b: linear(b, D, FFN)),
    ("GELU [B,L,1536]", gelu),
    ("Linear FFN 1536→384", lambda b: linear(b, FFN, D)),
    ("Add + LayerNorm", add_norm),
]


def thop_report():
    _, model = load()
    ids = torch.randint(1000, model.bert.config.vocab_size, (1, L))
    mask = torch.ones_like(ids)
    macs, params, layers = profile(model, inputs=(ids, mask), verbose=False, ret_layer_info=True)
    print(f"THOP, вход TOKEN_IDS/ATTENTION_MASK [1, {L}]: {macs / 1e9:.3f} GMAC = {2 * macs / 1e9:.3f} GFLOP, "
          f"параметров {params / 1e6:.2f} M")

    modules = dict(model.named_modules())
    by_type = {}

    def walk(tree, prefix):
        for name, (ops, _, children) in tree.items():
            path = f"{prefix}.{name}" if prefix else name
            if children:
                walk(children, path)
            elif ops:
                kind = type(modules[path]).__name__
                by_type[kind] = by_type.get(kind, 0) + ops

    walk(layers, "")
    for kind, ops in sorted(by_type.items(), key=lambda item: -item[1]):
        print(f"  {kind}: {ops / 1e9:.4f} GMAC")


def roofline():
    print(f"\nA10: {A10_FLOPS / 1e12:.1f} TFLOP/с FP32 / {A10_BANDWIDTH / 1e9:.0f} ГБ/с = порог {RIDGE:.1f} FLOP/байт, L = {L}\n")
    print("| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |")
    print("|---|---:|---:|---:|---:|---|")
    rows = BLOCK + [("Блок целиком", lambda b: tuple(map(sum, zip(*(f(b) for _, f in BLOCK)))))]
    for name, fn in rows:
        for b in (4, 32, 128, 512):
            flop, traffic = fn(b)
            ai = flop / traffic
            bound = "вычисления" if ai > RIDGE else "память"
            print(f"| {name} | {b} | {flop:.3e} | {traffic:.3e} | {ai:.1f} | {bound} |")
    matmul_b1 = sum(f(1)[0] for name, f in BLOCK if name.startswith(("Linear", "QK", "PV")))
    print(f"\nМатричные умножения одного блока при B=1: {matmul_b1 / 1e9:.3f} GFLOP, шести блоков: {6 * matmul_b1 / 1e9:.3f}")


if __name__ == "__main__":
    thop_report()
    roofline()

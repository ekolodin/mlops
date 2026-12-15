"""Оценка вычислений all-MiniLM-L6-v2: THOP при B=1 и теоретический Roofline для A10.

Запуск: python flops.py  (печатает таблицы в Markdown для отчёта)
"""

import torch
from thop import profile

from export import load

SEQ = 128          # длина последовательности для всех оценок
D = 384            # hidden_size
H = 12             # число голов
DH = D // H        # размер головы, 32
FF = 1536          # intermediate_size
BYTES = 4          # FP32

# NVIDIA A10 datasheet: FP32 31.2 TFLOPS (без Tensor Cores), память GDDR6 600 GB/s.
A10_FLOPS = 31.2e12
A10_BW = 600e9
RIDGE = A10_FLOPS / A10_BW  # ≈ 52 FLOP/байт


def thop_estimate():
    _, model = load()
    token_ids = torch.randint(1000, 20000, (1, SEQ))
    attention_mask = torch.ones_like(token_ids)
    with torch.no_grad():
        macs, params = profile(model, inputs=(token_ids, attention_mask), verbose=False)
    linear_macs = 6 * SEQ * (4 * D * D + 2 * D * FF) + 0  # 6 блоков × (Q,K,V,O + FFN)
    attn_macs = 6 * 2 * H * SEQ * SEQ * DH                # QK^T и P·V
    print(f"THOP, вход TOKEN_IDS/ATTENTION_MASK [1, {SEQ}]:")
    print(f"  MAC = {macs / 1e6:.2f} M, параметров = {params / 1e6:.2f} M")
    print(f"  FLOP = 2·MAC = {2 * macs / 1e9:.3f} GFLOP")
    print(f"  Проверка: MAC всех nn.Linear энкодера = {linear_macs / 1e6:.2f} M")
    print(f"  Не учтено THOP: матмулы attention QK^T и P·V = {attn_macs / 1e6:.2f} M MAC "
          f"(+{2 * attn_macs / 1e9:.3f} GFLOP), softmax, GELU, residual, пулинг")
    print(f"  Полная оценка ≈ {2 * (linear_macs + attn_macs) / 1e9:.3f} GFLOP")


def gemm(name, m, k, n, weights=True):
    """[m, k] × [k, n]: FLOP = 2mkn; трафик = чтение A и B (+bias) и запись C."""
    flop = 2 * m * k * n
    elements = m * k + k * n + (n if weights else 0) + m * n
    return name, flop, BYTES * elements


def layers(b):
    """Основные слои одного блока BERT при батче b и длине SEQ."""
    n = b * SEQ  # число токенов
    qkt_flop = 2 * b * H * SEQ * SEQ * DH
    qkt_bytes = BYTES * (2 * n * D + b * H * SEQ * SEQ)              # чтение Q, K; запись scores
    softmax_flop = 5 * b * H * SEQ * SEQ                              # scale, max, exp, sum, div
    softmax_bytes = BYTES * 2 * b * H * SEQ * SEQ + BYTES * n         # scores → probs (+маска)
    pv_flop = 2 * b * H * SEQ * SEQ * DH
    pv_bytes = BYTES * (b * H * SEQ * SEQ + n * D + n * D)            # чтение P, V; запись контекста
    ln_flop = 8 * n * D
    ln_bytes = BYTES * (2 * n * D + 2 * D)
    gelu_flop = 8 * n * FF
    gelu_bytes = BYTES * 2 * n * FF
    return [
        gemm(f"Linear Q/K/V/O [{b}·{SEQ}, {D}]×[{D}, {D}]", n, D, D),
        gemm(f"Linear FFN up [{b}·{SEQ}, {D}]×[{D}, {FF}]", n, D, FF),
        gemm(f"Linear FFN down [{b}·{SEQ}, {FF}]×[{FF}, {D}]", n, FF, D),
        (f"Attention QKᵀ [{b}·{H}, {SEQ}, {DH}]×[{DH}, {SEQ}]", qkt_flop, qkt_bytes),
        (f"Softmax [{b}, {H}, {SEQ}, {SEQ}]", softmax_flop, softmax_bytes),
        (f"Attention P·V [{b}·{H}, {SEQ}, {SEQ}]×[{SEQ}, {DH}]", pv_flop, pv_bytes),
        (f"LayerNorm [{b}·{SEQ}, {D}]", ln_flop, ln_bytes),
        (f"GELU [{b}·{SEQ}, {FF}]", gelu_flop, gelu_bytes),
    ]


def block(b):
    """Целый блок: Q, K, V, O (4 линейных), QKᵀ, softmax, P·V, 2×residual+LayerNorm, FFN, GELU."""
    rows = {name.split(" [")[0]: (f, t) for name, f, t in layers(b)}
    n = b * SEQ
    flop = traffic = 0
    for key, times in [("Linear Q/K/V/O", 4), ("Linear FFN up", 1), ("Linear FFN down", 1),
                       ("Attention QKᵀ", 1), ("Softmax", 1), ("Attention P·V", 1),
                       ("LayerNorm", 2), ("GELU", 1)]:
        f, t = rows[key]
        flop += times * f
        traffic += times * t
    # Два residual-сложения: чтение двух [n, D], запись одного.
    flop += 2 * n * D
    traffic += 2 * BYTES * 3 * n * D
    return f"Блок BERT целиком (6 в модели)", flop, traffic


def roofline_table():
    print(f"\nПорог A10: {A10_FLOPS / 1e12:.1f} TFLOPS / {A10_BW / 1e9:.0f} GB/s = {RIDGE:.1f} FLOP/байт\n")
    print("| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |")
    print("|---|---:|---:|---:|---:|---|")
    for b in (4, 32, 128, 512):
        for name, flop, traffic in layers(b) + [block(b)]:
            intensity = flop / traffic
            bound = "вычисления" if intensity > RIDGE else "память"
            print(f"| {name} | {b} | {flop:.3e} | {traffic:.3e} | {intensity:.1f} | {bound} |")


if __name__ == "__main__":
    thop_estimate()
    roofline_table()

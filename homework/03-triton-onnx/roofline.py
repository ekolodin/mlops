"""Теоретическая оценка Roofline для одного трансформер-блока MiniLM на A10 (FP32).

Модель: FP32, 4 байта на элемент; каждая операция один раз читает свои входы
и веса и один раз пишет выход (без кэша и слияния операций). Смещения (bias)
не учитываются: это < 0.3% FLOP и трафика.

Запуск: python roofline.py  — печатает таблицу в Markdown.
"""

from dataclasses import dataclass

# Параметры all-MiniLM-L6-v2 (config.json): hidden 384, 12 голов, FFN 1536.
D, HEADS, FFN = 384, 12, 1536
HEAD_DIM = D // HEADS
SEQ_LEN = 128
BATCHES = (4, 32, 128, 512)
BYTES = 4

# NVIDIA A10 datasheet: FP32 31.2 TFLOPS (без Tensor Cores), память GDDR6 600 GB/s.
A10_FP32_FLOPS = 31.2e12
A10_BANDWIDTH = 600e9
RIDGE = A10_FP32_FLOPS / A10_BANDWIDTH  # FLOP/байт

# Приближённая стоимость поэлементных операций, FLOP на элемент.
SOFTMAX_FLOP = 5     # масштаб 1/√d_h, вычитание max, exp, сумма, деление
LAYERNORM_FLOP = 8   # среднее, отклонение, дисперсия, rsqrt, нормировка, γ·x+β
GELU_FLOP = 8        # erf-GELU, оценка
ADD_FLOP = 1         # остаточная связь


@dataclass
class Op:
    name: str
    shape: str
    flop: float
    traffic: float  # байт


def linear(name: str, b: int, d_in: int, d_out: int) -> Op:
    m = b * SEQ_LEN
    return Op(name, f"[{b}·{SEQ_LEN}, {d_in}] × [{d_in}, {d_out}]",
              2 * m * d_in * d_out,
              BYTES * (m * d_in + d_in * d_out + m * d_out))


def block_ops(b: int) -> list[Op]:
    tokens = b * SEQ_LEN * D
    scores = b * HEADS * SEQ_LEN * SEQ_LEN
    hidden = b * SEQ_LEN * FFN
    return [
        linear("Q, K, V, O (каждая)", b, D, D),
        Op("Q·Kᵀ", f"[{b}·{HEADS}, {SEQ_LEN}, {HEAD_DIM}] × [{HEAD_DIM}, {SEQ_LEN}]",
           2 * b * HEADS * SEQ_LEN * SEQ_LEN * HEAD_DIM,
           BYTES * (2 * tokens + scores)),
        Op("softmax", f"[{b}, {HEADS}, {SEQ_LEN}, {SEQ_LEN}]",
           SOFTMAX_FLOP * scores, BYTES * 2 * scores),
        Op("P·V", f"[{b}·{HEADS}, {SEQ_LEN}, {SEQ_LEN}] × [{SEQ_LEN}, {HEAD_DIM}]",
           2 * b * HEADS * SEQ_LEN * SEQ_LEN * HEAD_DIM,
           BYTES * (scores + 2 * tokens)),
        linear("FFN1", b, D, FFN),
        Op("GELU", f"[{b}, {SEQ_LEN}, {FFN}]", GELU_FLOP * hidden, BYTES * 2 * hidden),
        linear("FFN2", b, FFN, D),
        Op("LayerNorm (каждый)", f"[{b}, {SEQ_LEN}, {D}]",
           LAYERNORM_FLOP * tokens, BYTES * (2 * tokens + 2 * D)),
        Op("residual add (каждый)", f"[{b}, {SEQ_LEN}, {D}]",
           ADD_FLOP * tokens, BYTES * 3 * tokens),
    ]


# Сколько раз операция встречается в блоке.
REPEATS = {"Q, K, V, O (каждая)": 4, "LayerNorm (каждый)": 2, "residual add (каждый)": 2}


def bound(intensity: float) -> str:
    return "вычисления" if intensity >= RIDGE else "память"


def fmt(x: float) -> str:
    return f"{x:.3e}"


def main() -> None:
    print(f"A10: {A10_FP32_FLOPS / 1e12:.1f} TFLOPS FP32 / {A10_BANDWIDTH / 1e9:.0f} GB/s "
          f"= {RIDGE:.1f} FLOP/байт (порог)\n")
    print("| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |")
    print("|---|---:|---:|---:|---:|---|")
    for b in BATCHES:
        ops = block_ops(b)
        for op in ops:
            ai = op.flop / op.traffic
            print(f"| {op.name}: {op.shape} | {b} | {fmt(op.flop)} | {fmt(op.traffic)} | {ai:.1f} | {bound(ai)} |")
        total_flop = sum(op.flop * REPEATS.get(op.name, 1) for op in ops)
        total_traffic = sum(op.traffic * REPEATS.get(op.name, 1) for op in ops)
        ai = total_flop / total_traffic
        print(f"| **Блок целиком** (L={SEQ_LEN}) | {b} | {fmt(total_flop)} | {fmt(total_traffic)} | "
              f"{ai:.1f} | {bound(ai)} |")

    # Для объяснения влияния батча на один слой: Q-проекция при разных B.
    print("\nQ-проекция 384→384, интенсивность по B:")
    for b in (1, 2, 4, 32, 512):
        op = linear("Q", b, D, D)
        print(f"  B={b:<4} {op.flop / op.traffic:6.1f} FLOP/байт")
    print(f"  предел при B→∞: 2·d_in·d_out / (4·(d_in+d_out)) = {2 * D * D / (BYTES * 2 * D):.1f}")


if __name__ == "__main__":
    main()

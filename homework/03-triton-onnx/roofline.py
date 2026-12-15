"""Теоретическая оценка одного блока MiniLM без запуска больших батчей."""

from pathlib import Path

from transformers import AutoConfig

from export import MAX_LENGTH, MODEL_NAME, REVISION


BATCH_SIZES = (4, 32, 128, 512)
A10_THRESHOLD = 31.2e12 / 600e9
REPORT = Path(__file__).parent / "report" / "roofline.md"


def matmul(m, k, n, copies=1):
    """[m, k] @ [k, n]. Каждая независимая пара матриц читается один раз."""
    flops = 2 * m * k * n
    traffic = 4 * (m * k + k * n + m * n)
    return copies * flops, copies * traffic


def block_costs(batch, config):
    length = MAX_LENGTH
    hidden = config.hidden_size
    heads = config.num_attention_heads
    width = hidden // heads
    intermediate = config.intermediate_size
    tokens = batch * length
    elements = tokens * hidden
    scores = batch * heads * length * length

    # В Linear все токены используют одну матрицу весов.
    yield "Q, K, V (3 × D → D)", matmul(tokens, hidden, hidden, copies=3)
    # В attention у каждой головы каждого предложения своя пара матриц.
    yield "QKᵀ (L×d @ d×L)", matmul(length, width, length, batch * heads)
    yield "Масштаб, маска и softmax [B,H,L,L]", (
        7 * scores, 4 * (2 * scores + batch * length)
    )
    yield "AV (L×L @ L×d)", matmul(length, length, width, batch * heads)
    yield "Выход attention (D → D)", matmul(tokens, hidden, hidden)
    yield "FFN (D → F)", matmul(tokens, hidden, intermediate)
    yield "GELU [B,L,F]", (5 * tokens * intermediate, 8 * tokens * intermediate)
    yield "FFN (F → D)", matmul(tokens, intermediate, hidden)
    yield "Два сложения [B,L,D]", (2 * elements, 2 * 4 * 3 * elements)
    yield "Две LayerNorm [B,L,D]", (
        2 * 4 * elements, 2 * 4 * (2 * elements + 2 * hidden)
    )


def build_report(config):
    heads = config.num_attention_heads
    hidden = config.hidden_size
    lines = [
        "# Один блок MiniLM в FP32",
        "",
        f"L = {MAX_LENGTH} позиций, D = {hidden} признаков, H = {heads} голов, "
        f"d = D/H = {hidden // heads}, F = {config.intermediate_size} признаков в FFN.",
        f"Порог [NVIDIA A10](https://www.nvidia.com/content/dam/en-zz/Solutions/"
        f"Data-Center/a10/pdf/datasheet-new/nvidia-a10-datasheet.pdf) для обычного "
        f"FP32 равен 31,2 TFLOP/с ÷ 600 ГБ/с = {A10_THRESHOLD:g} FLOP/байт.",
        "",
        "## Допущения и формулы",
        "",
        "- [M,K] @ [K,N] требует 2MKN FLOP и 4(MK + KN + MN) байт. "
        "В Linear M = BL. Смещения опущены. Q, K и V считаются отдельно.",
        "- QKᵀ и AV выполняются BH раз. Каждое произведение требует 2BHL²d FLOP. "
        "Матрицы оценок и весов A сохраняются между операциями.",
        "- Масштабирование, прибавление маски [B,L] и softmax объединены. "
        "На элемент отведено 2 + 5 операций (оценка максимума, вычитание, "
        "exp, суммирование, деление). Трафик равен 4(2BHL² + BL) байт.",
        "- GELU приближённо стоит 5 операций на элемент (erf считается за одну). "
        "Читается и записывается по BLF элементов.",
        "- Каждое остаточное сложение требует BLD FLOP и 12BLD байт. "
        "Для каждой LayerNorm принята оценка THOP 4BLD FLOP и "
        "4(2BLD + 2D) байт с учётом масштаба и смещения.",
        "- Промежуточные выходы каждого этапа записываются и затем читаются. "
        "Перестановки осей, кэш и слияние соседних слоёв не учитываются. "
        "Интенсивность блока равна сумме FLOP, делённой на суммарный трафик.",
        "",
        "| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for batch in BATCH_SIZES:
        rows = list(block_costs(batch, config))
        total = tuple(sum(values) for values in zip(*(cost for _, cost in rows)))
        rows.append(("**Блок целиком**", total))
        for name, (flops, traffic) in rows:
            intensity = flops / traffic
            limit = "память" if intensity < A10_THRESHOLD else "вычисления"
            lines.append(f"| {name} | {batch} | {flops} | {traffic} | "
                         f"{intensity:.2f} | {limit} |")
    lines.extend([
        "",
        "При росте B в выходной проекции attention одни и те же D² весов "
        "используются для большего числа токенов. Интенсивность растёт "
        "к пределу D/4. У QKᵀ обе матрицы зависят от входа, поэтому FLOP "
        "и трафик растут пропорционально B, а их отношение постоянно.",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    config = AutoConfig.from_pretrained(MODEL_NAME, revision=REVISION)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(build_report(config), encoding="utf-8")
    print(REPORT)

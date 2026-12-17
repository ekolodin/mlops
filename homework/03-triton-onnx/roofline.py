TOKENS = 32
HIDDEN = 384
HEADS = 12
FFN = 1536
A10_RIDGE = 31.2e12 / 600e9


def main():
    print("| Операция | B | FLOP | Байт | FLOP/байт | Ограничение |")
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    for batch in (4, 32, 128, 512):
        token_count = batch * TOKENS
        activation = token_count * HIDDEN
        scores = batch * HEADS * TOKENS**2
        projection = (2 * token_count * HIDDEN**2, 4 * (2 * activation + HIDDEN**2))
        ffn = (2 * token_count * HIDDEN * FFN, 4 * (token_count * (HIDDEN + FFN) + HIDDEN * FFN))
        rows = [
            ("Q, K, V", 3 * projection[0], 3 * projection[1]),
            ("QKᵀ и PV", 4 * batch * TOKENS**2 * HIDDEN, 4 * (4 * activation + 2 * scores)),
            ("Выходная проекция", *projection),
            ("Одна проекция FFN", *ffn),
        ]
        for name, flops, byte_count in rows:
            intensity = flops / byte_count
            limit = "память" if intensity < A10_RIDGE else "вычисления"
            print(f"| {name} | {batch} | {flops} | {byte_count} | {intensity:.2f} | {limit} |")


if __name__ == "__main__":
    main()

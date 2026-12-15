"""THOP-оценка FLOP энкодера (B=1) и roofline-таблица по слоям для B = 4, 32, 128, 512 (Nvidia A10)."""

from collections import defaultdict

import torch
from thop import profile

from export import Encoder

# A10 (datasheet): FP32 31.2 TFLOPS (без Tensor Cores), память 600 GB/s.
PEAK_FLOPS = 31.2e12
BANDWIDTH = 600e9
RIDGE = PEAK_FLOPS / BANDWIDTH  # FLOP/байт
BYTES = 4


def main():
    model = Encoder().eval().net
    x = torch.randn(1, 3, 224, 224)
    macs, params, info = profile(model, inputs=(x,), ret_layer_info=True, verbose=False)
    print(f"THOP: вход {tuple(x.shape)}, сумма ops={macs:,.0f}, параметров={params:,.0f}")

    # Разбивка THOP по типам модулей: собственные ops модуля = ops узла минус ops дочерних.
    by_type = defaultdict(lambda: [0, 0])
    modules = dict(model.named_modules())

    def collect(tree, prefix=""):
        for n, (ops, _, sub) in tree.items():
            full = f"{prefix}.{n}" if prefix else n
            own = ops - sum(c[0] for c in sub.values())
            t = type(modules[full]).__name__
            by_type[t][0] += 1
            by_type[t][1] += own
            collect(sub, full)

    collect(info)
    print("THOP по типам модулей (MACs для Conv/Linear, 'ops' для BN/пулинга; активации THOP считает нулём):")
    for t, (cnt, ops) in sorted(by_type.items(), key=lambda kv: -kv[1][1]):
        if ops:
            print(f"  {t:22s} count={cnt:3d} ops={ops:,.0f}")

    # 1 MAC = 2 FLOP только у свёрток и линейных слоёв. BN и пулинг THOP считает отдельными ops.
    total_ops = int(round(macs))
    accounted = sum(int(ops) for _, ops in by_type.values())
    if accounted != total_ops:
        raise SystemExit(f"Разбивка THOP {accounted} не сходится с суммой ops {total_ops}")
    mac_ops = sum(int(ops) for name, (_, ops) in by_type.items() if name in {"Conv2d", "Linear"})
    other_ops = total_ops - mac_ops
    flop = 2 * mac_ops + other_ops
    print(f"FLOP = 2*Conv/Linear + прочие ops = {flop:,.0f} (MAC={mac_ops:,.0f}, прочие={other_ops:,.0f})")

    # Формы слоёв хуками.
    shapes = {}
    def hook(name):
        def f(m, i, o):
            shapes[name] = (tuple(i[0].shape), tuple(o.shape))
        return f
    for n, m in modules.items():
        if isinstance(m, torch.nn.Conv2d):
            m.register_forward_hook(hook(n))
    with torch.no_grad():
        model(x)
    # Выбираем: stem, первый depthwise, первый pointwise-expand из блока 2, conv_head.
    names = ["conv_stem", "blocks.1.0.conv_pw", "blocks.1.0.conv_dw", "blocks.3.0.conv_dw", "conv_head"]
    rows = []
    for name in names:
        m = modules[name]
        (_, cin, hin, win), (_, cout, hout, wout) = shapes[name]
        k = m.kernel_size[0]
        g = m.groups
        kind = "depthwise" if g > 1 else ("1x1" if k == 1 else f"{k}x{k}")
        label = f"{name}: Conv {kind} {cin}->{cout}, {hin}x{win}->{hout}x{wout}"
        weights = cout * (cin // g) * k * k
        for b in (4, 32, 128, 512):
            flop = 2 * b * hout * wout * cout * (cin // g) * k * k
            traffic = BYTES * (b * cin * hin * win + weights + b * cout * hout * wout)
            rows.append((label, b, flop, traffic))
    # Поэлементный слой: Hardswish после conv_stem (B,16,112,112): ~ 5 FLOP/элемент (add, clamp, mul, div), read+write.
    for b in (4, 32, 128, 512):
        n = b * 16 * 112 * 112
        rows.append(("bn1 (BatchNorm+Hardswish после stem, 16x112x112): fused ~7 FLOP/элемент", b, 7 * n, BYTES * 2 * n))
    lines = ["| Слой и формы | B | FLOP | Трафик, байт | FLOP/байт | Ограничение на A10 |", "|---|---:|---:|---:|---:|---|"]
    for label, b, flop, traffic in rows:
        ai = flop / traffic
        lim = "вычисления" if ai > RIDGE else "память"
        lines.append(f"| {label} | {b} | {flop:.3e} | {traffic:.3e} | {ai:.1f} | {lim} |")
    print(f"\nПорог A10: {PEAK_FLOPS:.3e} / {BANDWIDTH:.3e} = {RIDGE:.1f} FLOP/байт\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

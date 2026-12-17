"""
Per-layer FLOP и трафик памяти для одного transformer-блока MiniLM-L6-v2.
H=384, F=1536, n_heads=12, d=32, L=64, FP32=4 байта.
"""
H, F, N, L = 384, 1536, 12, 64
D = H // N
BYTES = 4

A10_FP32_TFLOPS = 31.2
A10_BW_GBps = 600.0
RIDGE = (A10_FP32_TFLOPS * 1e12) / (A10_BW_GBps * 1e9)


def per_layer(B):
    return [
        ("QKV (3 Linear H→H)",
         6 * B * L * H * H,
         4 * (3 * H * H + B * L * H + 3 * B * L * H),
         "FLOP = 3 · 2·B·L·H²",
         "bytes = 4·(3H² + B·L·H + 3·B·L·H)"),
        ("QK^T",
         2 * B * N * L * L * D,
         4 * (2 * B * L * H + B * N * L * L),
         "FLOP = 2·B·N·L²·D",
         "bytes = 4·(2·B·L·H + B·N·L²)"),
        ("Softmax",
         5 * B * N * L * L,
         4 * (2 * B * N * L * L),
         "FLOP ≈ 5·B·N·L²",
         "bytes = 4·2·B·N·L²"),
        ("Attn×V",
         2 * B * N * L * L * D,
         4 * (B * N * L * L + 2 * B * L * H),
         "FLOP = 2·B·N·L²·D",
         "bytes = 4·(B·N·L² + 2·B·L·H)"),
        ("OutProj (Linear H→H)",
         2 * B * L * H * H,
         4 * (H * H + 2 * B * L * H),
         "FLOP = 2·B·L·H²",
         "bytes = 4·(H² + 2·B·L·H)"),
        ("FFN (H→F→H)",
         4 * B * L * H * F,
         4 * (2 * H * F + 2 * B * L * H + 2 * B * L * F),
         "FLOP = 4·B·L·H·F",
         "bytes = 4·(2·H·F + 2·B·L·H + 2·B·L·F)"),
    ]


print(f"A10 ridge point = {RIDGE:.1f} FLOP/byte\n")
for B in (4, 32, 128, 512):
    print(f"=== B = {B} ===")
    print(f"{'Layer':<28} {'FLOP':>16} {'Bytes':>14} {'FLOP/B':>8} {'bound':>8}")
    print("-" * 80)
    for label, f, b, _, _ in per_layer(B):
        ai = f / b
        bound = "compute" if ai > RIDGE else "memory"
        print(f"{label:<28} {f:>16,.0f} {b:>14,.0f} {ai:>8.2f} {bound:>8}")
    print()
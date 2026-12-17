"""
Аналитический расчёт одного transformer-блока MiniLM-L6-v2.

Архитектура (из config.json):
  H = hidden_size         = 384
  F = intermediate_size   = 1536
  n_heads                 = 12  -> d = H / n_heads = 32
  L = seq_len             = 64
"""
H = 384
F = 1536
N_HEADS = 12
D = H // N_HEADS
L = 64
BYTES = 4  # FP32


def block_flops(B):
    qkv = 6 * B * L * H * H
    qk = 2 * B * N_HEADS * L * L * D
    av = 2 * B * N_HEADS * L * L * D
    out_proj = 2 * B * L * H * H
    ffn = 4 * B * L * H * F
    return qkv + qk + av + out_proj + ffn


def block_bytes(B):
    qkv = 4 * (3 * H * H + B * L * H + 3 * B * L * H)
    qk = 4 * (2 * B * L * H + B * N_HEADS * L * L)
    softmax = 4 * (2 * B * N_HEADS * L * L)
    av = 4 * (B * N_HEADS * L * L + B * L * H + B * L * H)
    out_proj = 4 * (H * H + 2 * B * L * H)
    ffn1 = 4 * (H * F + B * L * H + B * L * F)
    ffn2 = 4 * (F * H + B * L * F + B * L * H)
    return qkv + qk + softmax + av + out_proj + ffn1 + ffn2


A10_FP32_TFLOPS = 31.2
A10_BW_GBps = 600.0
ridge = (A10_FP32_TFLOPS * 1e12) / (A10_BW_GBps * 1e9)
print(f"A10 ridge point: {ridge:.1f} FLOP/byte\n")

print(f"{'B':>5} | {'FLOP':>15} | {'Bytes':>15} | {'FLOP/byte':>10} | bound")
print("-" * 70)
for B in (1, 4, 32, 128, 512):
    f = block_flops(B)
    b = block_bytes(B)
    ai = f / b
    bound = "compute" if ai > ridge else "memory"
    print(f"{B:>5} | {f:>15,.0f} | {b:>15,.0f} | {ai:>10.2f} | {bound}")
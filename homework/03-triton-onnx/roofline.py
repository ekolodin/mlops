"""Analytical FP32 FLOP/traffic estimates; no large-batch inference is run."""

import csv
import json

from settings import ROOT, SEQ_LEN

A10_THRESHOLD = 31.2e12 / 600e9


def rows_for_batch(b):
    s, h, a, i = SEQ_LEN, 384, 12, 1536
    n, m, f = b * s * h, b * a * s * s, b * s * i
    # Each tuple is (label, FLOP, number of transferred FP32 elements).
    # These are separate operations; intermediates are written, then reread.
    return [
        ("Q,K,V: 3 x [B,128,384]@[384,384]", 6*b*s*h*h + 3*n, 6*n + 3*h*h + 3*h),
        ("QK^T: [B,12,128,32]@[B,12,32,128]", 2*b*s*s*h, 2*n + m),
        ("Scale + additive mask: [B,12,128,128]", 2*m, 2*m + b*s),
        ("Softmax: [B,12,128,128]", 5*m, 2*m),
        ("AV: [B,12,128,128]@[B,12,128,32]", 2*b*s*s*h, m + 2*n),
        ("Attention output: [B,128,384]@[384,384]", 2*b*s*h*h + n, 2*n + h*h + h),
        ("Residual add (each of 2): [B,128,384]", n, 3*n),
        ("LayerNorm (each of 2): [B,128,384]", 8*n, 2*n + 2*h),
        ("FFN up: [B,128,384]@[384,1536]", 2*b*s*h*i + f, n + h*i + i + f),
        ("GELU: [B,128,1536]", 8*f, 2*f),
        ("FFN down: [B,128,1536]@[1536,384]", 2*b*s*i*h + n, f + i*h + h + n),
    ]


def main():
    rows = []
    for b in (4, 32, 128, 512):
        operations = rows_for_batch(b)
        for label, flops, elements in operations:
            traffic = 4 * elements
            intensity = flops / traffic
            rows.append({
                "layer_and_shapes": label, "batch": b, "flops": flops,
                "traffic_bytes": traffic, "flops_per_byte": round(intensity, 6),
                "a10_limit": "compute" if intensity >= A10_THRESHOLD else "memory",
            })
        # Two residual additions and two LayerNorms per transformer block.
        total_f = sum(f for _, f, _ in operations) + operations[6][1] + operations[7][1]
        total_t = 4 * (sum(t for _, _, t in operations) + operations[6][2] + operations[7][2])
        rows.append({
            "layer_and_shapes": "One complete block (2 residuals, 2 LayerNorms)",
            "batch": b, "flops": total_f, "traffic_bytes": total_t,
            "flops_per_byte": round(total_f / total_t, 6),
            "a10_limit": "compute" if total_f / total_t >= A10_THRESHOLD else "memory",
        })
    with (ROOT / "report" / "roofline.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "report" / "roofline_metrics.json").write_text(json.dumps({
        "fp32_tflops": 31.2, "bandwidth_GB_s": 600,
        "threshold_flop_per_byte": A10_THRESHOLD, "sequence_length": SEQ_LEN,
        "hidden_size": 384, "heads": 12, "head_size": 32, "ffn_size": 1536,
        "rows": rows,
    }, indent=2) + "\n")
    print(f"A10 FP32 ridge point: {A10_THRESHOLD:.1f} FLOP/byte; wrote {len(rows)} rows")


if __name__ == "__main__":
    main()

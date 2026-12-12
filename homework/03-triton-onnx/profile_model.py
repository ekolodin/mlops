"""THOP counts MACs for Linear and both functional attention matrix products."""

import json

import torch
from thop import profile

from encoder import SentenceEncoder
from settings import ROOT, SEQ_LEN


def count_linear(module, inputs, output):
    # One MAC is one multiply-accumulate, converted to two FLOP afterwards.
    macs = output.numel() * module.in_features
    module.total_ops += macs


def zero_ops(module, inputs, output):
    pass


def count_attention(module, inputs, output):
    # THOP treats a custom-counted module as a unit: Q/K/V children are not
    # added separately. Include their Linear MACs HERE to avoid losing them.
    hidden = inputs[0]
    batch, length, width = hidden.shape
    qkv_macs = 3 * batch * length * width * module.all_head_size
    qk_and_av_macs = 2 * batch * length * length * module.all_head_size
    module.total_ops += qkv_macs + qk_and_av_macs


def main():
    torch.set_num_threads(2)
    model = SentenceEncoder().cpu().float().eval()
    ids = torch.full((1, SEQ_LEN), 1000, dtype=torch.int64)
    mask = torch.ones_like(ids)
    attention_type = type(model.backbone.encoder.layer[0].attention.self)
    with torch.inference_mode():
        macs, _ = profile(model, inputs=(ids, mask), custom_ops={
            torch.nn.Linear: count_linear,
            torch.nn.LayerNorm: zero_ops,
            attention_type: count_attention,
        }, verbose=False)
    config = model.backbone.config
    h, length, inner = config.hidden_size, SEQ_LEN, config.intermediate_size
    expected = config.num_hidden_layers * (
        4 * length * h * h + 2 * length * length * h + 2 * length * h * inner
    )
    if int(macs) != expected:
        raise AssertionError(f"THOP={macs} MAC, analytical major matmuls={expected}")
    record = {
        "input_shapes": {"TOKEN_IDS": [1, SEQ_LEN], "ATTENTION_MASK": [1, SEQ_LEN]},
        "parameters": sum(p.numel() for p in model.parameters()),
        "macs": int(macs), "flops": int(2 * macs),
        "counted": "All Linear matrix products, QK^T and attention-probability times V",
        "excluded": "Bias additions, embedding lookup, LayerNorm, softmax, GELU, residuals, masking, mean pooling and normalization",
        "attention_hook_includes_qkv": True,
    }
    (ROOT / "report" / "thop_metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

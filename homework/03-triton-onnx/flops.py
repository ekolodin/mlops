"""Оценка FLOP энкодера через THOP при B=1.

Запуск из homework/03-triton-onnx/:  python flops.py
"""

import copy
from collections import defaultdict

import torch
from thop import profile
from transformers import AutoModel, AutoTokenizer

from export import MODEL_ID, REVISION, Encoder

SEQ_LEN = 128  # фиксированная длина входа: строка дополняется паддингом до 128 токенов


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION)
    encoder = Encoder(model).eval()

    tokens = tokenizer(["Triton serves models over HTTP and gRPC."],
                       padding="max_length", max_length=SEQ_LEN, return_tensors="pt")
    inputs = (tokens["input_ids"], tokens["attention_mask"])

    # THOP вешает на модули хуки и буферы, поэтому профилируем копию.
    profiled = copy.deepcopy(encoder)
    with torch.no_grad():
        macs, params, layer_info = profile(profiled, inputs=inputs, verbose=False, ret_layer_info=True)

    # layer_info — вложенный словарь {имя_дочернего_модуля: (ops, params, вложенный словарь)}.
    by_type: dict[str, float] = defaultdict(float)

    def collect(module: torch.nn.Module, info: dict) -> None:
        for name, child in module.named_children():
            ops, _, sub = info[name]
            if len(list(child.children())) == 0:
                by_type[type(child).__name__] += ops
            else:
                collect(child, sub)

    collect(profiled, layer_info)

    print(f"Вход: TOKEN_IDS и ATTENTION_MASK формы {tuple(inputs[0].shape)}")
    print(f"Параметров в учтённых THOP слоях (без Embedding): {params / 1e6:.2f} M")
    print(f"THOP: {macs / 1e9:.3f} GMAC = {2 * macs / 1e9:.3f} GFLOP (1 MAC = 2 FLOP)")
    print("Вклад листовых модулей:")
    for name, ops in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<12} {ops / 1e6:12.2f} M ops")

    # Матричные умножения attention вызываются как функции, а не модули, и THOP их не видит.
    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    attn_macs = cfg.num_hidden_layers * 2 * cfg.num_attention_heads * SEQ_LEN * SEQ_LEN * head_dim
    print(f"Не учтено THOP: Q·Kᵀ и softmax·V — {attn_macs / 1e6:.1f} M MAC "
          f"({2 * attn_macs / 1e6:.1f} M FLOP) на {cfg.num_hidden_layers} слоях")


if __name__ == "__main__":
    main()

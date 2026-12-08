"""Экспорт all-MiniLM-L6-v2 в ONNX и сверка с PyTorch при B=1 и B=4.

Запуск из homework/03-triton-onnx/:  python export.py
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from check_export import check_export

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ONNX_PATH = Path(__file__).parent / "model_repository" / "encoder" / "1" / "model.onnx"
TOKENIZER_DIR = Path(__file__).parent / "model_repository" / "preprocess" / "1" / "tokenizer"
MAX_SEQ_LEN = 256  # max_seq_length из конфигурации sentence-transformers для этой модели


class Encoder(torch.nn.Module):
    """BERT → mean pooling по настоящим токенам → L2-нормализация, выход [B, D]."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        tokens = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(tokens.dtype)                 # [B, L, 1]
        summed = (tokens * mask).sum(dim=1)                                  # [B, D]
        counts = mask.sum(dim=1).clamp(min=1e-9)                             # [B, 1]
        return F.normalize(summed / counts, p=2, dim=-1)


def tokenize(tokenizer, texts: list[str]) -> dict[str, torch.Tensor]:
    return tokenizer(texts, padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="pt")


def main() -> None:
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION)
    encoder = Encoder(model).eval()

    # Тот же токенизатор нужен Python-бэкенду в Triton: сохраняем его рядом с model.py.
    tokenizer.save_pretrained(TOKENIZER_DIR)
    print(f"Токенизатор сохранён: {TOKENIZER_DIR}")

    # Синтетический батч из двух строк разной длины, чтобы в нём был паддинг.
    example = tokenize(tokenizer, ["A short sentence.", "A noticeably longer sentence with several more tokens."])

    batch = torch.export.Dim("batch", min=1, max=1024)
    seq = torch.export.Dim("seq", min=1, max=MAX_SEQ_LEN)
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        encoder,
        (example["input_ids"], example["attention_mask"]),
        str(ONNX_PATH),
        dynamo=True,
        input_names=["TOKEN_IDS", "ATTENTION_MASK"],
        output_names=["EMBEDDING"],
        dynamic_shapes={
            "input_ids": {0: batch, 1: seq},
            "attention_mask": {0: batch, 1: seq},
        },
        external_data=False,
    )
    print(f"ONNX сохранён: {ONNX_PATH}")

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    for t in session.get_inputs() + session.get_outputs():
        print(f"  {t.name}: {t.type} {t.shape}")

    checks = {
        1: ["Triton serves models over HTTP and gRPC."],
        4: [
            "ONNX is an open format for machine learning models.",
            "The quick brown fox jumps over the lazy dog.",
            "Embeddings map text to vectors.",
            "Batching several requests together usually raises throughput but adds latency for each one.",
        ],
    }
    for batch_size, texts in checks.items():
        tokens = tokenize(tokenizer, texts)
        with torch.no_grad():
            torch_result = encoder(tokens["input_ids"], tokens["attention_mask"])
        inputs = {
            "TOKEN_IDS": tokens["input_ids"].numpy().astype(np.int64),
            "ATTENTION_MASK": tokens["attention_mask"].numpy().astype(np.int64),
        }
        max_error = check_export(session, inputs, torch_result.detach().cpu().numpy())
        print(f"B={batch_size}: вход {tuple(tokens['input_ids'].shape)}, выход {tuple(torch_result.shape)}, "
              f"максимальная абсолютная ошибка: {max_error:.2e}")


if __name__ == "__main__":
    main()

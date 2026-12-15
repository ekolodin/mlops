"""Экспорт all-MiniLM-L6-v2 в ONNX и проверка чисел против PyTorch.

Эмбеддинг = среднее скрытых состояний последнего слоя по токенам с учётом
маски внимания (padding не учитывается), затем L2-нормализация. Это повторяет
конвейер sentence-transformers: Transformer → Pooling(mean) → Normalize.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModel, AutoTokenizer

from check_export import check_export

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_LENGTH = 256  # max_seq_length из sentence_bert_config.json модели

ROOT = Path(__file__).parent
ONNX_PATH = ROOT / "model_repository/minilm-encoder/1/model.onnx"
TOKENIZER_DIR = ROOT / "model_repository/minilm-preprocessor/1/tokenizer"

TEXTS = [
    "Triton Inference Server serves models from a model repository.",
    "A cat is sleeping on the warm windowsill.",
    "ONNX Runtime executes the exported graph on CPU.",
    "Short text.",
]


class MeanPoolingEncoder(torch.nn.Module):
    """BERT-энкодер + усреднение токенов по маске + L2-нормализация."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, token_ids, attention_mask):
        hidden = self.backbone(
            input_ids=token_ids,
            attention_mask=attention_mask,
            token_type_ids=torch.zeros_like(token_ids),
        ).last_hidden_state                                   # [B, L, 384]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)  # [B, L, 1]
        summed = (hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return torch.nn.functional.normalize(summed / counts, p=2, dim=1)


def load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    backbone = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, attn_implementation="eager")
    model = MeanPoolingEncoder(backbone).eval()
    return tokenizer, model


def tokenize(tokenizer, texts):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    return batch["input_ids"], batch["attention_mask"]


def export(model, tokenizer):
    # Синтетический батч из двух объектов разной длины (с padding).
    token_ids, attention_mask = tokenize(tokenizer, TEXTS[:2])
    batch = torch.export.Dim("batch", min=1, max=1024)
    sequence = torch.export.Dim("sequence", min=1, max=512)
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (token_ids, attention_mask),
        ONNX_PATH,
        dynamo=True,
        input_names=["TOKEN_IDS", "ATTENTION_MASK"],
        output_names=["EMBEDDING"],
        dynamic_shapes={
            "token_ids": {0: batch, 1: sequence},
            "attention_mask": {0: batch, 1: sequence},
        },
        external_data=False,  # один самодостаточный файл model.onnx
        opset_version=18,
    )
    print(f"ONNX сохранён: {ONNX_PATH} ({ONNX_PATH.stat().st_size / 2**20:.1f} МиБ)")


def compare(model, tokenizer, session, texts):
    token_ids, attention_mask = tokenize(tokenizer, texts)
    with torch.no_grad():
        torch_result = model(token_ids, attention_mask)
    inputs = {"TOKEN_IDS": token_ids.numpy(), "ATTENTION_MASK": attention_mask.numpy()}
    max_error = check_export(session, inputs, torch_result.detach().cpu().numpy())
    print(f"B={len(texts)}, вход {tuple(token_ids.shape)}, выход {tuple(torch_result.shape)}: "
          f"максимальная абсолютная ошибка {max_error:.2e}")
    return max_error


def main():
    torch.manual_seed(0)
    tokenizer, model = load()
    print(f"Модель {MODEL_ID}@{REVISION}, размерность эмбеддинга {model.backbone.config.hidden_size}")

    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(TOKENIZER_DIR)

    export(model, tokenizer)

    # Один и тот же файл ONNX для обоих батчей.
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    print("Входы ONNX:", [(i.name, i.shape, i.type) for i in session.get_inputs()])
    print("Выходы ONNX:", [(o.name, o.shape, o.type) for o in session.get_outputs()])
    compare(model, tokenizer, session, TEXTS[:1])
    compare(model, tokenizer, session, TEXTS[:4])

    # Дополнительно: совпадение с эталонным sentence-transformers, если он установлен.
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("sentence-transformers не установлен: дополнительная сверка пропущена")
        return
    reference = SentenceTransformer(MODEL_ID, revision=REVISION, device="cpu").encode(TEXTS)
    token_ids, attention_mask = tokenize(tokenizer, TEXTS)
    actual, = session.run(None, {"TOKEN_IDS": token_ids.numpy(), "ATTENTION_MASK": attention_mask.numpy()})
    print(f"ONNX vs sentence-transformers: {np.max(np.abs(actual - reference)):.2e}")


if __name__ == "__main__":
    main()

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

import onnxruntime as ort
from check_export import check_export

# Параметры модели и экспорта
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_LENGTH = 128
ONNX_PATH = "model.onnx"
EXPORT_BATCH_SIZE = 2
TEST_BATCH_SIZES = (1, 4)

class SentenceEncoder(nn.Module):
    """Энкодер текста с Mean Pooling и L2-нормализацией."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state # [B, L, 384]

        mask = attention_mask.unsqueeze(-1).float()

        sum_embeddings = (token_embeddings * mask).sum(dim = 1) # [B,384]
        sum_mask = mask.sum(dim=1).clamp(min=1e-9)

        sentence_embeddings = sum_embeddings / sum_mask
        sentence_embeddings = F.normalize(
            sentence_embeddings,
            p=2,
            dim=1
        )

        return sentence_embeddings


def load_model():
    """Загружает токенизатор и предобученную модель."""

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=REVISION
    )

    base_model = AutoModel.from_pretrained(
        MODEL_NAME,
        revision=REVISION
    )

    encoder = SentenceEncoder(base_model)
    encoder.eval()

    return encoder, tokenizer

def tokenize(tokenizer, texts):
    """Преобразует тексты во входные тензоры модели."""

    inputs = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    return inputs["input_ids"], inputs["attention_mask"]


def export_to_onnx(encoder):
    """Экспортирует энкодер в ONNX с динамическим батчем."""

    # Синтетические входные данные
    dummy_input_ids = torch.randint(
        low=0,
        high=encoder.model.config.vocab_size,
        size=(EXPORT_BATCH_SIZE, MAX_LENGTH),
        dtype=torch.long
    )

    dummy_attention_mask = torch.ones_like(dummy_input_ids)

    # Динамическая ось батча
    batch_dim = torch.export.Dim("batch", min=1)

    # Экспорт
    torch.onnx.export(
        encoder,
        (dummy_input_ids, dummy_attention_mask),
        ONNX_PATH,
        input_names=["TOKEN_IDS", "ATTENTION_MASK"],
        output_names=["EMBEDDING"],
        dynamo=True,
        dynamic_shapes={
            "input_ids": {0: batch_dim},
            "attention_mask": {0: batch_dim}
        },
        external_data=False
    )

    print(f"Модель успешно экспортирована в {ONNX_PATH}")

def validate_export(encoder, tokenizer):
    """Сравнивает результаты PyTorch и ONNX Runtime."""

    session = ort.InferenceSession(
        ONNX_PATH,
        providers=["CPUExecutionProvider"]
    )

    test_texts = [
        "I love cats",
        "Machine learning is very interesting",
        "Hello",
        "A dog is running"
    ]

    for batch_size in TEST_BATCH_SIZES:

        # Подготовка одинаковых входных данных
        input_ids, attention_mask = tokenize(
            tokenizer,
            test_texts[:batch_size]
        )

        # Инференс PyTorch
        with torch.no_grad():
            torch_result = encoder(input_ids, attention_mask)

        onnx_inputs = {
            "TOKEN_IDS": input_ids.numpy(),
            "ATTENTION_MASK": attention_mask.numpy()
        }

        max_error = check_export(
            session,
            onnx_inputs,
            torch_result.detach().cpu().numpy()
        )

        print(f"B={batch_size}, max_error={max_error:.2e}")

def main():
    encoder, tokenizer = load_model()

    export_to_onnx(encoder)

    validate_export(encoder, tokenizer)
    

if __name__ == "__main__":
    main()
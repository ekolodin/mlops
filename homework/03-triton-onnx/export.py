"""Экспорт all-MiniLM-L6-v2 в ONNX и сверка с PyTorch при B=1 и B=4."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

from check_export import check_export

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_LENGTH = 256

ROOT = Path(__file__).parent
ONNX_PATH = ROOT / "model_repository" / "minilm-onnx" / "1" / "model.onnx"
TOKENIZER_DIR = ROOT / "model_repository" / "minilm-tokenizer" / "1"

TEXTS = [
    "Triton serves the ONNX encoder on CPU.",
    "A sentence embedding is one vector per text.",
    "Short one.",
    "Mean pooling averages token states over the attention mask, padding is ignored.",
]


class MeanPoolEncoder(torch.nn.Module):
    """BERT-энкодер + среднее по токенам с маской + L2-нормировка, как в sentence-transformers."""

    def __init__(self, bert):
        super().__init__()
        self.bert = bert

    def forward(self, token_ids, attention_mask):
        hidden = self.bert(input_ids=token_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return torch.nn.functional.normalize(pooled, p=2, dim=1)


def load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    bert = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, attn_implementation="eager")
    return tokenizer, MeanPoolEncoder(bert).eval()


def tokenize(tokenizer, texts):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    return batch["input_ids"], batch["attention_mask"]


def main():
    torch.manual_seed(0)
    tokenizer, model = load()

    # Синтетический батч из двух объектов: случайные id токенов, у второго хвост закрыт маской.
    vocab = model.bert.config.vocab_size
    token_ids = torch.randint(1000, vocab, (2, 12))
    attention_mask = torch.ones_like(token_ids)
    attention_mask[1, 8:] = 0

    batch = torch.export.Dim("batch", min=1, max=1024)
    # Длина не меньше 2: в тексте всегда есть [CLS] и [SEP].
    seq = torch.export.Dim("seq", min=2, max=MAX_LENGTH)
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    program = torch.onnx.export(
        model,
        (token_ids, attention_mask),
        dynamo=True,
        opset_version=18,
        input_names=["TOKEN_IDS", "ATTENTION_MASK"],
        output_names=["EMBEDDING"],
        dynamic_shapes={"token_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
        external_data=False,
    )
    program.save(str(ONNX_PATH), external_data=False)
    print(f"ONNX: {ONNX_PATH} ({ONNX_PATH.stat().st_size / 2**20:.1f} МиБ)")

    hf_hub_download(MODEL_ID, "tokenizer.json", revision=REVISION, local_dir=TOKENIZER_DIR)

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    print("Входы:", [(i.name, i.type, i.shape) for i in session.get_inputs()])
    print("Выходы:", [(o.name, o.type, o.shape) for o in session.get_outputs()])

    for size in (1, 4):
        ids, mask = tokenize(tokenizer, TEXTS[:size])
        with torch.no_grad():
            torch_result = model(ids, mask)
        inputs = {"TOKEN_IDS": ids.numpy(), "ATTENTION_MASK": mask.numpy()}
        max_error = check_export(session, inputs, torch_result.detach().cpu().numpy())
        print(f"B={size}, вход {tuple(ids.shape)}, выход {tuple(torch_result.shape)}: "
              f"максимальная абсолютная ошибка {max_error:.2e}")

    assert np.isclose(np.linalg.norm(torch_result.numpy(), axis=1), 1).all()


if __name__ == "__main__":
    main()

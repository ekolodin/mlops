"""Export the sentence encoder and compare the same ONNX graph at two batch sizes."""
import hashlib
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from check_export import check_export

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
LENGTH = 64
ROOT = Path(__file__).resolve().parent
ONNX_PATH = ROOT / "model_repository/encoder/1/model.onnx"
TOKENIZER_PATH = ROOT / "model_repository/preprocess/1/tokenizer.json"


class SentenceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(
            MODEL, revision=REVISION, add_pooling_layer=False, attn_implementation="eager"
        )

    def forward(self, token_ids, attention_mask):
        hidden = self.bert(input_ids=token_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return nn.functional.normalize(pooled, p=2, dim=1)


def sample(batch_size):
    ids = torch.randint(1000, 10000, (batch_size, LENGTH))
    lengths = torch.arange(batch_size) * 5 % (LENGTH - 8) + 8
    mask = (torch.arange(LENGTH)[None, :] < lengths[:, None]).long()
    return ids * mask, mask


def export():
    torch.manual_seed(42)
    model = SentenceEncoder().eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    backend = tokenizer.backend_tokenizer
    backend.enable_truncation(max_length=LENGTH)
    backend.enable_padding(length=LENGTH, pad_id=tokenizer.pad_token_id, pad_token=tokenizer.pad_token)
    backend.save(str(TOKENIZER_PATH))

    batch = torch.export.Dim("batch", min=1, max=512)
    with torch.inference_mode():
        torch.onnx.export(
            model, sample(2), ONNX_PATH, dynamo=True, dynamic_shapes=({0: batch}, {0: batch}),
            input_names=["TOKEN_IDS", "ATTENTION_MASK"], output_names=["EMBEDDING"],
            opset_version=18, external_data=False,
        )
        onnx.checker.check_model(str(ONNX_PATH))
        session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
        print("SHA-256", hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest())
        for size in (1, 4):
            ids, mask = sample(size)
            expected = model(ids, mask).numpy()
            assert expected.shape == (size, 384)
            inputs = {"TOKEN_IDS": ids.numpy(), "ATTENTION_MASK": mask.numpy()}
            error = check_export(session, inputs, expected)
            print(f"B={size}, shape={expected.shape}, max_abs_error={error:.9g}")


if __name__ == "__main__":
    export()

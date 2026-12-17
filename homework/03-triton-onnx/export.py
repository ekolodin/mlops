import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
from transformers import AutoModel, AutoTokenizer
from torch.export import Dim

from check_export import check_export

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ONNX_PATH = "model.onnx"


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION)
    base = AutoModel.from_pretrained(MODEL_NAME, revision=REVISION)
    base.eval()

    emb_dim = base.config.hidden_size
    print(f"Embedding dim: {emb_dim}")

    class EmbeddingModel(nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            last = out.last_hidden_state                      # [B, T, H]
            mask = attention_mask.unsqueeze(-1).float()       # [B, T, 1]
            summed = (last * mask).sum(dim=1)                 # [B, H]
            counts = mask.sum(dim=1).clamp(min=1e-9)          # [B, 1]
            return summed / counts

    wrapper = EmbeddingModel(base).eval()

    texts = ["hello world", "mlops homework number three"]
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    batch_dim = Dim("batch", min=1)
    seq_dim = Dim("seq", min=1)
    dynamic_shapes = {
        "input_ids": {0: batch_dim, 1: seq_dim},
        "attention_mask": {0: batch_dim, 1: seq_dim},
    }

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            ONNX_PATH,
            dynamo=True,
            input_names=["INPUT_IDS", "ATTENTION_MASK"],
            output_names=["EMBEDDING"],
            dynamic_shapes=dynamic_shapes,
            opset_version=18,
        )
    print(f"Exported: {ONNX_PATH}")

    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

    for B in (1, 4):
        texts_b = [f"sample text number {i}" for i in range(B)]
        e = tokenizer(texts_b, return_tensors="pt", padding=True, truncation=True, max_length=64)
        ids = e["input_ids"]
        mask = e["attention_mask"]

        with torch.no_grad():
            torch_out = wrapper(ids, mask).cpu().numpy()

        inputs = {
            "INPUT_IDS": ids.numpy(),
            "ATTENTION_MASK": mask.numpy(),
        }
        max_error = check_export(session, inputs, torch_out)
        print(f"B={B}  max abs error = {max_error:.2e}")


if __name__ == "__main__":
    main()
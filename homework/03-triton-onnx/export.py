from pathlib import Path

import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as functional
from thop import profile
from thop.vision.basic_hooks import zero_ops
from transformers import AutoModel, AutoTokenizer

from check_export import check_export


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEQUENCE_LENGTH = 32
EMBEDDING_SIZE = 384
INPUT_NAMES = ("TOKEN_IDS", "ATTENTION_MASK")
ROOT = Path(__file__).resolve().parent
ONNX_PATH = ROOT / "model_repository/encoder/1/model.onnx"
TOKENIZER_PATH = ROOT / "model_repository/tokenize/1/tokenizer.json"


class TextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            MODEL_ID, revision=REVISION, attn_implementation="eager", add_pooling_layer=False
        )

    def forward(self, token_ids, attention_mask):
        tokens = self.encoder(
            input_ids=token_ids, attention_mask=attention_mask, return_dict=False
        )[0]
        mask = attention_mask.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return functional.normalize(pooled, p=2, dim=1)


def synthetic_inputs():
    generator = torch.Generator().manual_seed(42)
    token_ids = torch.randint(100, 30000, (4, SEQUENCE_LENGTH), generator=generator)
    mask = (torch.arange(SEQUENCE_LENGTH) < torch.tensor([8, 13, 21, 32])[:, None]).long()
    return token_ids * mask, mask


def main():
    torch.set_num_threads(1)
    model = TextEncoder().eval()
    token_ids, mask = synthetic_inputs()
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, use_fast=True)
    tokenizer.backend_tokenizer.save(str(TOKENIZER_PATH))

    batch = torch.export.Dim("batch", min=1, max=512)
    torch.onnx.export(
        model,
        (token_ids[:2], mask[:2]),
        ONNX_PATH,
        input_names=list(INPUT_NAMES),
        output_names=["EMBEDDING"],
        opset_version=18,
        dynamo=True,
        dynamic_shapes=({0: batch}, {0: batch}),
        external_data=False,
    )
    onnx.checker.check_model(ONNX_PATH)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(ONNX_PATH, options, providers=["CPUExecutionProvider"])
    for batch_size in (1, 4):
        inputs = token_ids[:batch_size], mask[:batch_size]
        with torch.inference_mode():
            reference = model(*inputs).numpy()
        if reference.shape != (batch_size, EMBEDDING_SIZE):
            raise RuntimeError(f"Unexpected embedding shape {reference.shape}")
        onnx_inputs = dict(zip(INPUT_NAMES, (tensor.numpy() for tensor in inputs), strict=True))
        max_error = check_export(session, onnx_inputs, reference)
        print(f"B={batch_size}: shape={reference.shape}, max_abs_error={max_error:.9e}")

    macs, _ = profile(
        model,
        inputs=(token_ids[:1], mask[:1]),
        custom_ops={torch.nn.LayerNorm: zero_ops, torch.nn.Softmax: zero_ops},
        verbose=False,
    )
    print(f"THOP linear and attention products: {int(macs)} MAC, {int(2 * macs)} FLOP")


if __name__ == "__main__":
    main()

"""Export once; check that exact file at B=1 and B=4 against eval PyTorch."""

import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from check_export import check_export
from encoder import SentenceEncoder
from settings import EMBED_DIM, MAX_BATCH, ONNX_PATH, ROOT, SEQ_LEN, MODEL_ID, REVISION


def synthetic(batch, vocab_size, generator):
    ids = torch.randint(999, vocab_size, (batch, SEQ_LEN), generator=generator)
    lengths = torch.randint(8, SEQ_LEN + 1, (batch,), generator=generator)
    mask = (torch.arange(SEQ_LEN)[None, :] < lengths[:, None]).to(torch.int64)
    ids = ids * mask
    ids[:, 0] = 101
    ids[torch.arange(batch), lengths - 1] = 102
    return ids, mask


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = SentenceEncoder().cpu().float().eval()
    rng = torch.Generator().manual_seed(42)
    inputs = synthetic(2, model.backbone.config.vocab_size, rng)
    batch = torch.export.Dim("batch", min=1, max=MAX_BATCH)
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    # The second axis is deliberately fixed (padding/truncation to SEQ_LEN).
    with torch.inference_mode():
        torch.onnx.export(
            model, inputs, str(ONNX_PATH),
            input_names=["TOKEN_IDS", "ATTENTION_MASK"],
            output_names=["EMBEDDING"], opset_version=18,
            dynamo=True,
            dynamic_shapes=({0: batch}, {0: batch}),
            external_data=False,
        )
    onnx.checker.check_model(str(ONNX_PATH))
    digest = hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(ONNX_PATH), sess_options=options, providers=["CPUExecutionProvider"]
    )
    first_dim = session.get_inputs()[0].shape[0]
    if not isinstance(first_dim, str):
        raise AssertionError(f"Batch axis must be dynamic: {first_dim}")
    results = []
    with torch.inference_mode():
        for size in (1, 4):
            ids, mask = synthetic(size, model.backbone.config.vocab_size, rng)
            reference = model(ids, mask).numpy()
            assert reference.shape == (size, EMBED_DIM)
            error = check_export(
                session, {"TOKEN_IDS": ids.numpy(), "ATTENTION_MASK": mask.numpy()}, reference
            )
            results.append({"batch": size, "shape": list(reference.shape), "max_abs_error": error})
            print(f"B={size}: shape={reference.shape}; max_abs_error={error:.9e}")
    assert digest == hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest()
    record = {
        "model_id": MODEL_ID, "revision": REVISION, "opset": 18,
        "onnx_sha256": digest, "sequence_length": SEQ_LEN,
        "embedding_dim": EMBED_DIM, "dynamic_batch_symbol": first_dim,
        "rtol": 1e-3, "atol": 1e-4, "checks": results,
    }
    (ROOT / "report" / "export_metrics.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()

import argparse

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from client import DEFAULT_URL, infer
from export import EMBEDDING_SIZE, MODEL_ID, ONNX_PATH, REVISION, SEQUENCE_LENGTH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(ONNX_PATH, options, providers=["CPUExecutionProvider"])
    texts = [
        "A rescue team reached stranded hikers after the storm.",
        "A stray cat found shelter in the station.",
        "Crème brûlée costs €6.",
        "A long sentence with many words " * 12,
    ]
    for batch in (texts[:1], texts):
        tokens = tokenizer(
            batch, padding="max_length", max_length=SEQUENCE_LENGTH,
            truncation=True, return_tensors="np",
        )
        reference, = session.run(None, {
            "TOKEN_IDS": tokens["input_ids"],
            "ATTENTION_MASK": tokens["attention_mask"],
        })
        actual = infer(batch, args.url)
        if actual.shape != reference.shape or actual.shape != (len(batch), EMBEDDING_SIZE):
            raise ValueError(f"Unexpected shapes: Triton {actual.shape}, ONNX {reference.shape}")
        if not np.isfinite(actual).all() or not np.isfinite(reference).all():
            raise ValueError("Non-finite embedding")
        np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4)
        print(f"B={len(batch)}: shape={actual.shape}, max_abs_error={np.max(np.abs(actual-reference)):.9e}")


if __name__ == "__main__":
    main()

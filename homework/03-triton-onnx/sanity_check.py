"""Compare a real ensemble response with independent local tokenization + ORT."""

import argparse
import hashlib
import json

import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient
from transformers import AutoTokenizer

from client import infer
from preprocessing import TextPreprocessor
from settings import EMBED_DIM, ENSEMBLE, ONNX_PATH, ROOT, SEQ_LEN, TOKENIZER_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    payload = json.loads((ROOT / "inputs.json").read_text())
    text = payload["data"][0]["TEXT"][0]
    samples = [text, "", "Привет, мир!", "padding and truncation " * 200]
    # AutoTokenizer is independent of the runtime preprocessing implementation.
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    native = tokenizer(
        samples, padding="max_length", max_length=SEQ_LEN,
        truncation=True, return_tensors="np", return_token_type_ids=False,
    )
    inputs = {
        "TOKEN_IDS": native["input_ids"].astype(np.int64),
        "ATTENTION_MASK": native["attention_mask"].astype(np.int64),
    }
    preprocessed = TextPreprocessor(TOKENIZER_DIR)(samples)
    for name in inputs:
        np.testing.assert_array_equal(preprocessed[name], inputs[name])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ONNX_PATH), options, providers=["CPUExecutionProvider"])
    with httpclient.InferenceServerClient(args.url) as client:
        if not client.is_model_ready(ENSEMBLE):
            raise RuntimeError(f"{ENSEMBLE} is not ready")
        for _ in range(args.warmup):
            infer(client, [text])
        results = []
        for batch in (1, 4):
            reference = session.run(None, {k: v[:batch] for k, v in inputs.items()})[0]
            actual = infer(client, samples[:batch])
            assert actual.shape == reference.shape == (batch, EMBED_DIM)
            np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4)
            error = float(np.max(np.abs(actual - reference)))
            results.append({"batch": batch, "shape": list(actual.shape), "max_abs_error": error})
            print(f"Triton vs local ORT B={batch}: max_abs_error={error:.9e}")
    (ROOT / "report" / "sanity_metrics.json").write_text(json.dumps({
        "server_url": args.url, "warmup_requests": args.warmup,
        "onnx_sha256": hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest(),
        "tokenizer_parity": True, "rtol": 1e-3, "atol": 1e-4, "checks": results,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

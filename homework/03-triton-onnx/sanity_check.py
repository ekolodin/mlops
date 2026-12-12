"""Compare a real Triton HTTP response to independent local HF preprocessing + ORT."""
import argparse
import json
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from export import LENGTH, MODEL, ONNX_PATH, REVISION, ROOT


def infer(url, texts):
    body = {"inputs": [{"name": "TEXT", "shape": [len(texts), 1], "datatype": "BYTES", "data": texts}],
            "outputs": [{"name": "EMBEDDING"}]}
    request = Request(url + "/v2/models/ensemble/infer", json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        output, = json.load(response)["outputs"]
    assert (output["name"], output["datatype"], output["shape"]) == ("EMBEDDING", "FP32", [len(texts), 384])
    return np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])


def check(url):
    with urlopen(url + "/v2/models/ensemble/ready", timeout=10) as response:
        assert response.status == 200
    print("Ensemble ready: HTTP 200")
    example = json.loads((ROOT / "inputs.json").read_text())["data"][0]["TEXT"][0]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    for texts in ([example], [example, "Snow in Oslo.", "Кофе в Москве", "long text " * LENGTH]):
        encoded = tokenizer(texts, padding="max_length", truncation=True, max_length=LENGTH, return_tensors="np")
        expected, = session.run(None, {"TOKEN_IDS": encoded["input_ids"], "ATTENTION_MASK": encoded["attention_mask"]})
        actual = infer(url, texts)
        assert np.isfinite(actual).all() and actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-5)
        print(f"HTTP vs ORT: shape={actual.shape}, max_abs_error={np.max(np.abs(actual-expected)):.9g}")
    for _ in range(20):
        infer(url, [example])
    print("Warm-up: 20 single-object requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8030")
    check(parser.parse_args().url.rstrip("/"))

"""Compare a real Triton ensemble response with local preprocessing and ORT."""
import base64
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tritonclient.http as http

from preprocess import preprocess

ROOT = Path(__file__).resolve().parent
encoded = base64.b64encode((ROOT / "sample.jpg").read_bytes())
pixels = preprocess(encoded)
session = ort.InferenceSession(str(ROOT / "model_repository/encoder/1/model.onnx"), providers=["CPUExecutionProvider"])
reference = session.run(None, {"PIXELS": pixels})[0]
client = http.InferenceServerClient(url="hw03-triton:8000")
assert client.is_model_ready("ensemble"), "Triton ensemble is not ready"
image = http.InferInput("IMAGE_B64", [1], "BYTES")
image.set_data_from_numpy(np.array([encoded], dtype=object))
for _ in range(5):
    actual = client.infer("ensemble", [image]).as_numpy("EMBEDDING")
assert actual.shape == reference.shape == (1, 1024)
np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4)
print(f"Sanity OK: shape={actual.shape}, max_abs_error={np.max(np.abs(actual-reference)):.9g}")

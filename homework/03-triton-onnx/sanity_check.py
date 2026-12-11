import base64
import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tritonclient.http as http
from PIL import Image
from timm.data import create_transform


def main():
    raw = Path("sample.jpg").read_bytes()
    cfg = json.loads(Path("model_repository/preprocess/1/preprocess.json").read_text())
    with Image.open(io.BytesIO(raw)) as image:
        pixels = create_transform(**cfg, is_training=False)(image.convert("RGB"))
    session = ort.InferenceSession("model_repository/encoder/1/model.onnx",
                                   providers=["CPUExecutionProvider"])
    expected, = session.run(["EMBEDDING"], {"PIXELS": pixels.numpy()[None]})
    payload = np.array([[base64.b64encode(raw)]], dtype=object)
    inp = http.InferInput("JPEG_BASE64", payload.shape, "BYTES")
    inp.set_data_from_numpy(payload)
    with http.InferenceServerClient("localhost:8000") as client:
        actual = client.infer("ensemble", [inp]).as_numpy("EMBEDDING")
    if actual is None or actual.shape != expected.shape or expected.shape != (1, 1024):
        raise ValueError("Ожидался EMBEDDING формы [1,1024]")
    if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ValueError("Получен NaN или Inf")
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    print(f"shape={actual.shape}, max_error={np.abs(actual - expected).max():.3e}")


if __name__ == "__main__":
    main()

"""Сравнить ответ ансамбля Triton с локальной предобработкой и ONNX Runtime."""

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import tritonclient.http as httpclient

SAMPLE_PATH = Path("sample.jpg")
ONNX_PATH = Path("model_repository/embedder-onnx/1/model.onnx")
TRITON_URL = "localhost:8000"
MODEL_NAME = "ensemble"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def local_preprocess(encoded: str) -> np.ndarray:
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
        rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        left = (256 - 224) // 2
        rgb = rgb.crop((left, left, left + 224, left + 224))
    pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    pixels = (pixels - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


def main():
    encoded = base64.b64encode(SAMPLE_PATH.read_bytes()).decode("utf-8")

    # 1. Локальный расчёт через ONNX Runtime
    pixels = local_preprocess(encoded)
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    (local_emb,) = session.run(None, {"PIXELS": pixels})

    # 2. Запрос в ансамбль Triton
    inp = httpclient.InferInput("IMAGE_B64", [1, 1], "BYTES")
    inp.set_data_from_numpy(np.array([[encoded]], dtype=object))
    out = httpclient.InferRequestedOutput("EMBEDDING")

    with httpclient.InferenceServerClient(url=TRITON_URL) as client:
        assert client.is_model_ready(MODEL_NAME), f"Модель {MODEL_NAME} не готова"
        resp = client.infer(model_name=MODEL_NAME, inputs=[inp], outputs=[out])
        triton_emb = resp.as_numpy("EMBEDDING")

    # 3. Проверка формы и близости координат (упадёт с ошибкой при расхождении)
    assert triton_emb.shape == local_emb.shape == (1, 1024), (
        f"Неверная форма: triton={triton_emb.shape}, local={local_emb.shape}"
    )
    assert np.isfinite(triton_emb).all(), "В ответе Triton есть NaN/Inf"
    np.testing.assert_allclose(triton_emb, local_emb, rtol=1e-3, atol=1e-4)

    max_diff = float(np.max(np.abs(triton_emb - local_emb)))
    print(f"OK | shape={triton_emb.shape} | max_abs_diff={max_diff:.2e}")


if __name__ == "__main__":
    main()

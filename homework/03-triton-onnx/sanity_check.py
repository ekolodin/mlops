import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image
from timm.data import create_transform, resolve_model_data_config

from export import load_encoder


if __name__ == "__main__":
    image_path = Path("sample.jpg")

    # Отправляем исходный JPEG в ансамбль Triton.
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "inputs": [{
            "name": "IMAGE_BASE64",
            "shape": [1, 1],
            "datatype": "BYTES",
            "data": [encoded],
        }],
        "outputs": [{"name": "EMBEDDING"}],
    }
    request = Request(
        "http://127.0.0.1:8000/v2/models/ensemble/infer",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        output = json.load(response)["outputs"][0]

    actual = np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])

    # Локально обрабатываем тот же JPEG по настройкам модели из timm.
    config = resolve_model_data_config(load_encoder())
    transform = create_transform(**config, is_training=False)
    with Image.open(image_path) as image:
        pixels = transform(image.convert("RGB")).unsqueeze(0).numpy()

    session = ort.InferenceSession("encoder.onnx", providers=["CPUExecutionProvider"])
    reference, = session.run(["EMBEDDING"], {"PIXELS": pixels})

    if actual.shape != reference.shape or actual.shape != (1, 1024):
        raise ValueError(f"Неожиданная форма: Triton {actual.shape}, локально {reference.shape}")

    np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4, equal_nan=False)
    print(f"Форма ответа Triton: {actual.shape}")
    print(f"Максимальная абсолютная ошибка: {np.max(np.abs(actual - reference)):.2e}")
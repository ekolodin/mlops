import base64
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import tritonclient.http as httpclient
from PIL import Image

from check_export import check_export

HERE = Path(__file__).parent
IMAGE_PATH = HERE / "img.jpeg"
ONNX_PATH = HERE / "model_repository/encoder/1/model.onnx"


def local_pixels():
    model = timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=False, num_classes=0)
    transform = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    with Image.open(IMAGE_PATH) as image:
        return transform(image.convert("RGB")).unsqueeze(0).numpy()


def triton_embedding():
    encoded = base64.b64encode(IMAGE_PATH.read_bytes()).decode("utf-8")
    image_input = httpclient.InferInput("IMAGE_B64", [1], "BYTES")
    image_input.set_data_from_numpy(np.array([encoded], dtype=object))
    with httpclient.InferenceServerClient(url="localhost:8000") as client:
        response = client.infer("embedder", inputs=[image_input])
    return response.as_numpy("EMBEDDING")


def main():
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    embedding = triton_embedding()
    max_error = check_export(session, {"PIXELS": local_pixels()}, embedding)
    print(f"Форма ответа Triton: {embedding.shape}")
    print(f"Максимальная абсолютная ошибка: {max_error:.2e}")


if __name__ == "__main__":
    main()

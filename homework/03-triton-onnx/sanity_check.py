"""Ансамбль Triton против локальной предобработки и ONNX Runtime на контрольной картинке."""

import argparse
import base64
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "model_repository/preprocess/1"))
from image_transforms import decode_image, to_pixels  # noqa: E402

ONNX_PATH = HERE / "model_repository/mobilenet_onnx/1/model.onnx"
EMBEDDING_SHAPE = (1, 1024)


def query_triton(client, model, b64):
    """Один объект в запросе: вход [1, 1] BYTES, выход [1, 1024]."""
    tensor = httpclient.InferInput("IMAGE_B64", [1, 1], "BYTES")
    tensor.set_data_from_numpy(np.array([[b64]], dtype=object))
    output = httpclient.InferRequestedOutput("EMBEDDING")
    return client.infer(model, [tensor], outputs=[output]).as_numpy("EMBEDDING")


def local_reference(b64):
    """Та же предобработка и тот же ONNX-файл, но через локальный ONNX Runtime."""
    pixels = to_pixels(decode_image(b64))[None]
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    return session.run(["EMBEDDING"], {"PIXELS": pixels})[0]


def timm_pixels_error(b64):
    """Сверка своей предобработки с eval-трансформом timm для этой модели."""
    import timm
    from timm.data import create_transform, resolve_model_data_config

    config = resolve_model_data_config(timm.create_model("mobilenetv3_small_100"))
    transform = create_transform(**config, is_training=False)
    image = decode_image(b64)
    return float(np.abs(transform(image).numpy() - to_pixels(image)).max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("--model", default="embed_image")
    parser.add_argument("--image", type=Path, default=HERE / "data/cats.jpg")
    parser.add_argument("--warmup", type=int, default=10, help="запросов прогрева после проверки")
    args = parser.parse_args()

    b64 = base64.b64encode(args.image.read_bytes())
    pixels_error = timm_pixels_error(b64)
    print(f"Предобработка против timm: максимальная абсолютная ошибка {pixels_error:.2e}")
    if pixels_error > 1e-5:
        sys.exit("FAIL: предобработка не совпадает с timm")

    client = httpclient.InferenceServerClient(args.url)
    if not client.is_model_ready(args.model):
        sys.exit(f"FAIL: модель {args.model} не готова")
    remote = query_triton(client, args.model, b64)
    local = local_reference(b64)
    print(f"Triton: {remote.shape}, локально: {local.shape}")
    if remote.shape != EMBEDDING_SHAPE or local.shape != EMBEDDING_SHAPE:
        sys.exit(f"FAIL: ожидали форму {EMBEDDING_SHAPE}")
    max_error = float(np.abs(remote - local).max())
    print(f"Triton против локального ONNX Runtime: максимальная абсолютная ошибка {max_error:.2e}")
    if not np.allclose(remote, local, rtol=1e-3, atol=1e-4):
        sys.exit("FAIL: эмбеддинги расходятся")

    for _ in range(args.warmup):
        query_triton(client, args.model, b64)
    print(f"OK: ансамбль совпадает с локальным расчётом; прогрев {args.warmup} запросами")


if __name__ == "__main__":
    main()

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image
import timm

from export import EMBEDDING_SIZE, MODEL_ID


ROOT = Path(__file__).resolve().parent


def infer(model_url, images, output_name):
    data = {
        "inputs": [
            {"name": "IMAGE_B64", "shape": [len(images), 1], "datatype": "BYTES", "data": images}
        ],
        "outputs": [{"name": output_name}],
    }
    request = Request(
        f"{model_url}/infer",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        (output,) = json.load(response)["outputs"]
    if output["name"] != output_name or output["datatype"] != "FP32":
        raise ValueError(f"Triton did not return FP32 {output_name}")
    return np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])


def timm_pixels(image):
    model = timm.create_model(MODEL_ID.removeprefix("timm/"), pretrained=False)
    config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**config, is_training=False)
    with Image.open(BytesIO(base64.b64decode(image, validate=True))) as decoded:
        return transform(decoded.convert("RGB")).numpy()[None]


def check_invalid_jpeg(model_url):
    malformed = base64.b64encode(b"not a JPEG").decode("ascii")
    try:
        infer(model_url, [malformed], "EMBEDDING")
    except HTTPError as error:
        with error:
            if error.code != 400:
                raise
            message = json.load(error)["error"]
        if "Invalid base64 JPEG" not in message:
            raise AssertionError(f"Unexpected HTTP 400 response: {message}") from error
        print(f"Invalid JPEG: HTTP {error.code}, {message}")
    else:
        raise AssertionError("Triton accepted an invalid JPEG")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--onnx", type=Path, default=ROOT / "artifacts" / "model.onnx")
    parser.add_argument("--input-data", type=Path, default=ROOT / "inputs.json")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")

    models_url = f"{args.url.rstrip('/')}/v2/models"
    model_url = f"{models_url}/image_embedding"
    with urlopen(f"{model_url}/ready", timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"Triton model is not ready (HTTP {response.status})")
        print(f"Ready: HTTP {response.status}")

    (image,) = json.loads(args.input_data.read_text(encoding="utf-8"))["data"][0]["IMAGE_B64"]
    for _ in range(args.warmup):
        infer(model_url, [image], "EMBEDDING")
    print(f"Warmup: {args.warmup} requests")

    pixels = timm_pixels(image)
    actual_pixels = infer(f"{models_url}/image_preprocessor", [image], "PIXELS")
    np.testing.assert_array_equal(actual_pixels, pixels)
    pixel_error = np.max(np.abs(actual_pixels - pixels))
    print(f"Preprocessing vs timm: shape={pixels.shape}, max_abs_error={pixel_error:.6e}")

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    for batch_size in (1, 4):
        actual = infer(model_url, [image] * batch_size, "EMBEDDING")
        batch = np.repeat(pixels, batch_size, axis=0)
        (expected,) = session.run(["EMBEDDING"], {"PIXELS": batch})
        shape = (batch_size, EMBEDDING_SIZE)
        if actual.shape != shape or expected.shape != shape:
            raise ValueError(f"Expected shape {shape}, got Triton {actual.shape} and ONNX {expected.shape}")
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError("Embedding contains NaN or infinity")
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
        error = np.max(np.abs(actual - expected))
        print(f"Triton B={batch_size} vs local ORT: shape={actual.shape}, max_abs_error={error:.6e}")

    check_invalid_jpeg(model_url)


if __name__ == "__main__":
    main()

"""Сравнивает эмбеддинг ансамбля Triton с локальным ONNX Runtime."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
import timm
from PIL import Image

from export import MODEL_NAME

ROOT = Path(__file__).resolve().parent
EXPECTED_SHAPE = (1, 1024)


def reference_embedding(image_bytes, onnx_path):
    model_config = timm.get_pretrained_cfg(MODEL_NAME).to_dict()
    data_config = timm.data.resolve_data_config(pretrained_cfg=model_config)
    transform = timm.data.create_transform(**data_config, is_training=False)
    with Image.open(BytesIO(image_bytes)) as image:
        pixels = transform(image.convert("RGB")).unsqueeze(0).numpy()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    embedding, = session.run(["EMBEDDING"], {"PIXELS": pixels})
    return embedding


def triton_embedding(url, image_bytes):
    payload = {
        "inputs": [{
            "name": "IMAGE_B64",
            "shape": [1, 1],
            "datatype": "BYTES",
            "data": [base64.b64encode(image_bytes).decode("ascii")],
        }],
        "outputs": [{"name": "EMBEDDING"}],
    }
    request = Request(
        f"{url.rstrip('/')}/v2/models/ensemble/infer",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        output, = json.load(response)["outputs"]
    if output["name"] != "EMBEDDING" or output["datatype"] != "FP32":
        raise ValueError(f"Неожиданный выход Triton: {output['name']} {output['datatype']}")
    return np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8510")
    parser.add_argument("--image", type=Path, default=ROOT / "control.jpg")
    parser.add_argument("--onnx", type=Path, default=ROOT / "model_repository/encoder/1/model.onnx")
    args = parser.parse_args()

    image = args.image.read_bytes()
    expected = reference_embedding(image, args.onnx)
    actual = triton_embedding(args.server, image)
    if expected.shape != EXPECTED_SHAPE or actual.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"Ожидалась форма {EXPECTED_SHAPE}, локально {expected.shape}, Triton {actual.shape}"
        )
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Эмбеддинг содержит NaN или бесконечность")
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    max_error = np.max(np.abs(actual - expected))
    print(f"Triton vs ONNX Runtime: shape={actual.shape}, max_abs_error={max_error:.2e}")


if __name__ == "__main__":
    main()

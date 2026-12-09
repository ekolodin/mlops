"""Compare the Triton ensemble with local preprocessing + the same ONNX file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model_repository" / "preprocess" / "1"))
from preprocessing import preprocess_image  # noqa: E402


def check(image_path: Path, url: str) -> float:
    encoded = image_path.read_bytes()
    pixels = preprocess_image(encoded)[None, ...]
    onnx_path = ROOT / "model_repository" / "mobilenet_onnx" / "1" / "model.onnx"
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    local = session.run(["EMBEDDING"], {"PIXELS": pixels})[0]

    client = httpclient.InferenceServerClient(url=url, verbose=False)
    if not client.is_model_ready("image_embedding"):
        raise RuntimeError("Модель image_embedding ещё не READY.")
    triton_input = httpclient.InferInput("IMAGE_BYTES", [1, 1], "BYTES")
    triton_input.set_data_from_numpy(np.asarray([[encoded]], dtype=object))
    requested_output = httpclient.InferRequestedOutput("EMBEDDING")
    output = None
    for _ in range(9):
        output = client.infer(
            "image_embedding", inputs=[triton_input], outputs=[requested_output]
        ).as_numpy("EMBEDDING")

    if output is None or output.shape != (1, 1024) or local.shape != output.shape:
        raise RuntimeError(f"Неверная форма: локально {local.shape}, Triton {output.shape}")
    if not np.isfinite(output).all():
        raise RuntimeError("Triton вернул NaN или бесконечность.")
    np.testing.assert_allclose(output, local, rtol=1e-3, atol=1e-4)
    error = float(np.max(np.abs(output - local)))
    print(f"Sanity check пройден: shape={output.shape}, max_abs_error={error:.3e}")
    return error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=ROOT / "fixtures" / "sample.jpg")
    parser.add_argument("--url", default="localhost:8000")
    args = parser.parse_args()
    check(args.image, args.url)


if __name__ == "__main__":
    main()

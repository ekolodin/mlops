"""Check real-image preprocessing + the exported ONNX against PyTorch locally."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from check_export import check_export
from encoder import load_encoder

ROOT = Path(__file__).resolve().parent
PREPROCESS_DIR = ROOT / "model_repository" / "preprocess" / "1"
sys.path.insert(0, str(PREPROCESS_DIR))
from preprocessing import preprocess_image  # noqa: E402


def main() -> None:
    torch.set_num_threads(1)
    image_path = ROOT / "fixtures" / "sample.jpg"
    onnx_path = ROOT / "model_repository" / "mobilenet_onnx" / "1" / "model.onnx"
    pixels = preprocess_image(image_path.read_bytes())[None, ...]
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    encoder, _ = load_encoder()
    encoder.eval()
    with torch.inference_mode():
        reference = encoder(torch.from_numpy(pixels)).cpu().numpy()
    max_error = check_export(session, {"PIXELS": pixels}, reference)
    result = {
        "fixture": str(image_path.relative_to(ROOT)),
        "input_shape": list(pixels.shape),
        "output_shape": list(reference.shape),
        "max_absolute_error": max_error,
        "rtol": 1e-3,
        "atol": 1e-4,
        "allclose": True,
        "scope": "local preprocessing + PyTorch vs ONNX; Triton HTTP not exercised",
    }
    report = ROOT / "report" / "local_pipeline_results.json"
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Локальная сверка пройдена: shape={reference.shape}, max_abs_error={max_error:.3e}")


if __name__ == "__main__":
    main()

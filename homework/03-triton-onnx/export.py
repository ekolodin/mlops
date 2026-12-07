"""Download pinned HF weights, export dynamic-batch ONNX and verify B=1/4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch

from check_export import check_export
from encoder import load_encoder
from settings import EMBEDDING_DIM, MODEL_ID, MODEL_REVISION, ONNX_OPSET

ROOT = Path(__file__).resolve().parent
PREPROCESS_DIR = ROOT / "model_repository" / "preprocess" / "1"
sys.path.insert(0, str(PREPROCESS_DIR))
from preprocessing import CROP_PCT, INPUT_SIZE, MEAN, RESIZE_SIZE, STD  # noqa: E402


def _check_model_preprocessing(backbone: torch.nn.Module) -> dict[str, object]:
    data_config = timm.data.resolve_model_data_config(backbone)
    cfg = backbone.pretrained_cfg
    expected = {
        "input_size": [3, INPUT_SIZE, INPUT_SIZE],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "interpolation": "bicubic",
        "crop_pct": CROP_PCT,
        "crop_mode": "center",
    }
    actual = {
        "input_size": list(data_config["input_size"]),
        "mean": list(data_config["mean"]),
        "std": list(data_config["std"]),
        "interpolation": str(cfg["interpolation"]).lower(),
        "crop_pct": float(cfg["crop_pct"]),
        "crop_mode": str(cfg["crop_mode"]).lower(),
    }
    if actual != expected:
        raise RuntimeError(f"Конфигурация модели и локальная предобработка расходятся: {actual}")
    if RESIZE_SIZE != round(INPUT_SIZE / float(data_config["crop_pct"])):
        raise RuntimeError("Неверный размер Resize для crop_pct модели.")
    if not np.allclose(np.asarray(MEAN).reshape(-1), data_config["mean"]):
        raise RuntimeError("MEAN не совпадает с конфигурацией модели.")
    if not np.allclose(np.asarray(STD).reshape(-1), data_config["std"]):
        raise RuntimeError("STD не совпадает с конфигурацией модели.")
    return actual


def export_and_check(output_path: Path, report_dir: Path) -> dict[str, object]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    encoder, backbone = load_encoder()
    encoder.eval()
    preprocess = _check_model_preprocessing(backbone)

    example = torch.randn(2, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
    batch = torch.export.Dim("batch", min=1, max=512)
    torch.onnx.export(
        encoder,
        (example,),
        f=str(output_path),
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        opset_version=ONNX_OPSET,
        dynamo=True,
        dynamic_shapes=({0: batch},),
        external_data=False,
    )

    onnx.checker.check_model(str(output_path), full_check=True)
    onnx_model = onnx.load(str(output_path), load_external_data=False)
    input_shape = onnx_model.graph.input[0].type.tensor_type.shape.dim
    output_shape = onnx_model.graph.output[0].type.tensor_type.shape.dim
    if input_shape[0].dim_param == "" or output_shape[0].dim_param == "":
        raise RuntimeError("Ось батча ONNX не динамическая.")
    if output_shape[1].dim_value != EMBEDDING_DIM:
        raise RuntimeError(f"Размерность выхода ONNX не {EMBEDDING_DIM}: {output_shape}")

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    if [item.name for item in session.get_inputs()] != ["PIXELS"]:
        raise RuntimeError(f"Неверные имена входов: {[item.name for item in session.get_inputs()]}")
    if [item.name for item in session.get_outputs()] != ["EMBEDDING"]:
        raise RuntimeError(f"Неверные имена выходов: {[item.name for item in session.get_outputs()]}")

    results: dict[str, object] = {}
    for batch_size in (1, 4):
        torch.manual_seed(2026 + batch_size)
        pixels = torch.randn(batch_size, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
        with torch.inference_mode():
            reference = encoder(pixels).cpu().numpy()
        input_array = pixels.cpu().numpy()
        error = check_export(session, {"PIXELS": input_array}, reference)
        actual = session.run(["EMBEDDING"], {"PIXELS": input_array})[0]
        results[str(batch_size)] = {
            "input_shape": list(input_array.shape),
            "output_shape": list(actual.shape),
            "max_absolute_error": error,
            "mean_absolute_error": float(np.mean(np.abs(actual - reference))),
            "rtol": 1e-3,
            "atol": 1e-4,
            "allclose": True,
        }
        print(f"B={batch_size}: выход {actual.shape}, max_abs_error={error:.3e}")

    manifest = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "embedding_dim": EMBEDDING_DIM,
        "opset": ONNX_OPSET,
        "input_name": "PIXELS",
        "output_name": "EMBEDDING",
        "preprocessing": preprocess,
        "pytorch_version": torch.__version__,
        "timm_version": timm.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "onnx_file": str(output_path.relative_to(ROOT)),
        "checks": results,
    }
    (report_dir / "export_results.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "model_repository" / "mobilenet_onnx" / "1" / "model.onnx",
    )
    parser.add_argument("--report-dir", type=Path, default=ROOT / "report")
    args = parser.parse_args()
    result = export_and_check(args.output, args.report_dir)
    print(f"Экспорт и проверки пройдены: {result['onnx_file']}")


if __name__ == "__main__":
    main()

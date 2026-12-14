"""Экспорт MobileNetV3 Small в ONNX и проверка двух размеров батча."""

import argparse
from pathlib import Path

import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from check_export import check_export

MODEL_NAME = "mobilenetv3_small_100.lamb_in1k"
MODEL_REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
PIXEL_SHAPE = (3, 224, 224)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "artifacts" / "model.onnx"


def load_encoder():
    weights = hf_hub_download(
        repo_id=f"timm/{MODEL_NAME}", filename="model.safetensors", revision=MODEL_REVISION
    )
    model = timm.create_model(MODEL_NAME, pretrained=False)
    model.load_state_dict(load_file(weights))
    model.reset_classifier(0)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    model = load_encoder()
    generator = torch.Generator().manual_seed(2026)
    pixels = torch.randn(4, *PIXEL_SHAPE, generator=generator, dtype=torch.float32)
    torch.onnx.export(
        model,
        (pixels[:2],),
        args.output,
        dynamo=True,
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        opset_version=18,
        external_data=False,
    )

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(args.output), sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    for batch_size in (1, 4):
        batch = pixels[:batch_size]
        with torch.inference_mode():
            reference = model(batch).numpy()
        max_error = check_export(session, {"PIXELS": batch.numpy()}, reference)
        print(f"B={batch_size}: shape={reference.shape}, max_abs_error={max_error:.2e}")
    print(f"ONNX: {args.output}")


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from check_export import check_export


MODEL_ID = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
IMAGE_SIZE = 224
EMBEDDING_SIZE = 1024
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "artifacts" / "model.onnx"


def load_encoder(weights: Path | None = None) -> torch.nn.Module:
    if weights is None:
        weights = Path(
            hf_hub_download(
                MODEL_ID,
                filename="model.safetensors",
                revision=REVISION,
                local_dir=DEFAULT_OUTPUT.parent / "weights",
            )
        )
    model = timm.create_model(MODEL_ID.removeprefix("timm/"), pretrained=False)
    model.load_state_dict(load_file(weights))
    model.reset_classifier(0)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MobileNetV3 Small to ONNX.")
    parser.add_argument("--weights", type=Path, help="Local model.safetensors")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    model = load_encoder(args.weights)
    pixels = torch.randn(
        4, 3, IMAGE_SIZE, IMAGE_SIZE, generator=torch.Generator().manual_seed(42)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (pixels[:2],),
        args.output,
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        opset_version=18,
        dynamo=True,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        external_data=False,
        verbose=False,
    )

    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        for batch_size in (1, 4):
            batch = pixels[:batch_size]
            reference = model(batch).numpy()
            expected_shape = (batch_size, EMBEDDING_SIZE)
            if reference.shape != expected_shape:
                raise ValueError(f"Expected shape {expected_shape}, got {reference.shape}")
            max_error = check_export(session, {"PIXELS": batch.numpy()}, reference)
            print(f"B={batch_size}: shape={reference.shape}, max_abs_error={max_error:.6e}")


if __name__ == "__main__":
    main()

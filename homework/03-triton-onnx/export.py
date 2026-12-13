from pathlib import Path

import onnxruntime as ort
import timm
import torch
from urllib.request import urlretrieve
from thop import profile
from thop.vision.basic_hooks import zero_ops

from check_export import check_export


MODEL_ID = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
ONNX = Path("model_repository/encoder/1/model.onnx")


def main():
    torch.manual_seed(42)

    weights = Path(".weights") / REVISION / "model.safetensors"
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        temporary = weights.with_suffix(".part")
        urlretrieve(f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/model.safetensors", temporary)
        temporary.replace(weights)

    model = timm.create_model("mobilenetv3_small_100", checkpoint_path=str(weights))
    model.reset_classifier(0)
    model.eval()

    pixels = torch.randn(4, 3, 224, 224)
    ONNX.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model, (pixels[:2],), ONNX, input_names=["PIXELS"], output_names=["EMBEDDING"],
        dynamo=True, dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=512)},),
        opset_version=18, external_data=False,
    )
    session = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])

    with torch.inference_mode():
        for size in (1, 4):
            batch = pixels[:size]
            reference = model(batch).numpy()
            assert reference.shape == (size, 1024)
            error = check_export(session, {"PIXELS": batch.numpy()}, reference)
            print(f"B={size}, max absolute error = {error:.8g}")

    excluded = {torch.nn.BatchNorm2d: zero_ops, torch.nn.AdaptiveAvgPool2d: zero_ops}
    macs, _ = profile(model, inputs=(pixels[:1],), custom_ops=excluded, verbose=False)
    print(f"Convolutions: {int(macs)} MAC, {int(2 * macs)} FLOP")


if __name__ == "__main__":
    main()

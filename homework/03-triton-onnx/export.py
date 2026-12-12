from pathlib import Path

import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download

from check_export import check_export

REPO_ID = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
ONNX_PATH = Path(__file__).parent / "model_repository/encoder/1/model.onnx"


def load_model():
    weights = hf_hub_download(REPO_ID, "model.safetensors", revision=REVISION)
    model = timm.create_model(
        "mobilenetv3_small_100",
        pretrained=True,
        pretrained_cfg_overlay=dict(file=weights),
        num_classes=0,
    )
    return model.eval()


def main():
    model = load_model()
    example = torch.randn(2, 3, 224, 224)
    batch = torch.export.Dim("batch", min=1, max=1024)

    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (example,),
        ONNX_PATH,
        dynamo=True,
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        dynamic_shapes=({0: batch},),
        external_data=False,
    )

    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    torch.manual_seed(0)
    for batch_size in (1, 4):
        pixels = torch.randn(batch_size, 3, 224, 224)
        with torch.no_grad():
            torch_result = model(pixels)
        inputs = {"PIXELS": pixels.numpy()}
        max_error = check_export(session, inputs, torch_result.detach().cpu().numpy())
        print(f"B={batch_size}, форма {tuple(torch_result.shape)}")
        print(f"Максимальная абсолютная ошибка: {max_error:.2e}")


if __name__ == "__main__":
    main()

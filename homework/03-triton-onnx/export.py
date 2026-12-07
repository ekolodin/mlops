from pathlib import Path

import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download
from thop import profile
from thop.vision.basic_hooks import count_convNd

from check_export import check_export

MODEL_ID = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
MODEL_PATH = Path(__file__).parent / "model_repository/encoder/1/model.onnx"


def count_conv_flops(module, inputs, output):
    count_convNd(module, inputs, output)
    module.total_ops *= 2


def main():
    torch.set_num_threads(1)
    weights = hf_hub_download(MODEL_ID, "model.safetensors", revision=REVISION)
    model = timm.create_model("mobilenetv3_small_100", checkpoint_path=weights).eval()
    model.reset_classifier(0)
    rng = torch.Generator().manual_seed(42)
    pixels = torch.randn(4, 3, 224, 224, generator=rng)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (pixels[:2],),
            MODEL_PATH,
            input_names=["PIXELS"],
            output_names=["EMBEDDING"],
            dynamo=True,
            dynamic_shapes=({0: torch.export.Dim("batch")},),
            opset_version=18,
            external_data=False,
        )
        session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
        for batch in (1, 4):
            inputs = pixels[:batch]
            reference = model(inputs).numpy()
            assert reference.shape == (batch, 1024)
            error = check_export(session, {"PIXELS": inputs.numpy()}, reference)
            print(f"B={batch}, shape={reference.shape}, max_abs_error={error:.9g}")

        ops, _ = profile(model, inputs=(pixels[:1],), verbose=False)
        flops, _ = profile(
            model, inputs=(pixels[:1],), custom_ops={torch.nn.Conv2d: count_conv_flops}, verbose=False
        )
        print(f"THOP B=1: {ops:,.0f} raw ops, {flops:,.0f} FLOP with convolution MAC × 2")


if __name__ == "__main__":
    main()

"""Download a pinned MobileNetV3 and export one dynamic-batch ONNX encoder."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from thop import profile

from check_export import check_export
from preprocess import preprocess

REPO = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
DESTINATION = Path(__file__).parent / "model_repository/encoder/1/model.onnx"


def main():
    weights = hf_hub_download(REPO, "model.safetensors", revision=REVISION)
    model = timm.create_model("mobilenetv3_small_100", pretrained=False)
    model.load_state_dict(load_file(weights))
    model.reset_classifier(0)
    model.eval()
    # Verify our lightweight Pillow/NumPy backend transform against timm itself.
    import base64
    sample_path = Path(__file__).parent / "sample.jpg"
    transform = timm.data.create_transform(**timm.data.resolve_model_data_config(model), is_training=False)
    with Image.open(sample_path) as image:
        reference_pixels = transform(image.convert("RGB")).numpy()[None, ...]
    actual_pixels = preprocess(base64.b64encode(sample_path.read_bytes()))
    np.testing.assert_allclose(actual_pixels, reference_pixels, rtol=1e-5, atol=1e-6)
    print(f"Preprocessing agrees with timm: max_abs_error={np.max(np.abs(actual_pixels-reference_pixels)):.9g}", flush=True)
    torch.manual_seed(2026)
    sample = torch.randn(4, 3, 224, 224)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model, (sample,), str(DESTINATION), dynamo=True,
            input_names=["PIXELS"], output_names=["EMBEDDING"],
            dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=512)},),
            opset_version=18, external_data=False,
        )
        session = ort.InferenceSession(str(DESTINATION), providers=["CPUExecutionProvider"])
        for batch in (1, 4):
            values = sample[:batch]
            result = model(values).cpu().numpy()
            error = check_export(session, {"PIXELS": values.numpy()}, result)
            print(f"B={batch}, shape={result.shape}, max_abs_error={error:.9g}", flush=True)
        macs, params = profile(model, inputs=(sample[:1],), verbose=True)
        print(f"THOP B=1 total_ops={macs:.0f} params={params:.0f}", flush=True)
        print(f"Pinned revision: {REVISION}; ONNX: {DESTINATION}", flush=True)


if __name__ == "__main__":
    main()

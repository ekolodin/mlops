import onnxruntime as ort
import timm
import torch

from check_export import check_export

MODEL = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "ea69c2f278f32bebe45aff8d26494d1e0caca5a8"

torch.manual_seed(42)
model = timm.create_model(
    f"hf-hub:{MODEL}@{REVISION}", pretrained=True, num_classes=0
).eval()

pixels = torch.randn(2, 3, 224, 224)
torch.onnx.export(
    model,
    (pixels,),
    "model.onnx",
    input_names=["PIXELS"],
    output_names=["EMBEDDING"],
    dynamo=True,
    dynamic_shapes=({0: torch.export.Dim("batch")},),
    opset_version=18,
    external_data=False,
)

session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
with torch.no_grad():
    for batch in (1, 4):
        pixels = torch.randn(batch, 3, 224, 224)
        reference = model(pixels).numpy()
        error = check_export(session, {"PIXELS": pixels.numpy()}, reference)
        print(f"B={batch}, форма={reference.shape}, максимальная ошибка={error:.2e}")

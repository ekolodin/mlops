import torch
import timm
import onnxruntime as ort
from check_export import check_export

revision = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"

model = timm.create_model(
    f"hf-hub:timm/mobilenetv3_small_100.lamb_in1k@{revision}",
    pretrained=True,
    num_classes=0
)

model.eval()

image = torch.rand(2, 3, 224, 224)

torch.onnx.export(
    model,
    (image,),
    "model.onnx",
    input_names=["PIXELS"],
    output_names=["EMBEDDING"],
    dynamo=True,
    dynamic_shapes=({0: torch.export.Dim("batch")},),
    opset_version=18,
    external_data=False
)

session = ort.InferenceSession(
    "model.onnx",
    providers=["CPUExecutionProvider"]
)

with torch.inference_mode():
    for batch_size in [1, 4]:
        x = torch.rand(batch_size, 3, 224, 224)

        reference = model(x).numpy()

        error = check_export(
            session,
            {"PIXELS": x.numpy()},
            reference
        )

        print(f"B={batch_size}: error={error:.2e}")
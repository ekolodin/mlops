import timm
import torch
import json

from pathlib import Path
from check_export import check_export

import onnxruntime as ort


MODEL_ID = "timm/mobilenetv3_small_100.lamb_in1k"


REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
torch.manual_seed(42)

model = timm.create_model(
    f"hf-hub:{MODEL_ID}@{REVISION}",
    pretrained=True,
    num_classes=0,
    cache_dir="model_repository/.cache"
)

model.eval()

cfg = model.pretrained_cfg
channels, height, width = cfg["input_size"]

preprocess_cfg = {
    "input_size": list(cfg["input_size"]),
    "interpolation": cfg["interpolation"],
    "crop_pct": cfg["crop_pct"],
    "mean": list(cfg["mean"]),
    "std": list(cfg["std"]),
}

config_path = Path("model_repository/preprocess/1/preprocess.json")
config_path.write_text(json.dumps(preprocess_cfg, indent=2))

print("preprocess_cfg:", preprocess_cfg)

example = torch.randn(2, channels, height, width, dtype=torch.float32)
output_path = Path("model_repository/encoder/1/model.onnx")

output_path.parent.mkdir(parents=True, exist_ok=True)

torch.onnx.export(
    model,
    (example,),
    str(output_path),
    input_names=["PIXELS"],
    output_names=["EMBEDDING"],
    dynamo=True,
    dynamic_shapes=({0: torch.export.Dim("batch")},),
)

session = ort.InferenceSession(
    str(output_path),
    providers=["CPUExecutionProvider"],
)


for batch_size in (1, 4):
    x = torch.randn(batch_size, channels, height, width, dtype=torch.float32)

    with torch.inference_mode():
        reference = model(x)

    error = check_export(
        session,
        {"PIXELS": x.cpu().numpy()},
        reference.cpu().numpy(),
    )

    print(
        f"B={batch_size}, "
        f"shape={tuple(reference.shape)}, "
        f"max_error={error:.3e}"
    )
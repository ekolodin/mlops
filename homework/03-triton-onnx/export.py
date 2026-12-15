"""Экспорт timm/mobilenetv3_small_100.lamb_in1k (эмбеддинг до классификатора) в ONNX + проверка числами."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download
from torch.export import Dim

from check_export import check_export

REPO = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
OUT = Path(__file__).parent / "model_repository/encoder/1/model.onnx"


class Encoder(torch.nn.Module):
    """MobileNetV3 без классификатора (num_classes=0): [B,3,224,224] -> [B,1024]."""

    def __init__(self):
        super().__init__()
        weights = hf_hub_download(REPO, "model.safetensors", revision=REVISION)
        self.net = timm.create_model(
            "mobilenetv3_small_100.lamb_in1k",
            pretrained=True,
            num_classes=0,
            pretrained_cfg_overlay={"file": weights},
        )

    def forward(self, pixels):
        return self.net(pixels)


def main():
    torch.manual_seed(0)
    model = Encoder().eval()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(2, 3, 224, 224)  # синтетический батч из двух объектов
    torch.onnx.export(
        model,
        (example,),
        OUT,
        dynamo=True,
        opset_version=18,
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        dynamic_shapes={"pixels": {0: Dim("batch", min=1, max=512)}},
    )
    print("saved", OUT, OUT.stat().st_size, "bytes")

    session = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    print("ONNX inputs:", [(i.name, i.shape) for i in session.get_inputs()])
    print("ONNX outputs:", [(o.name, o.shape) for o in session.get_outputs()])
    for batch in (1, 4):
        pixels = torch.randn(batch, 3, 224, 224)
        with torch.no_grad():
            reference = model(pixels).detach().cpu().numpy()
        error = check_export(session, {"PIXELS": pixels.numpy()}, reference)
        print(f"B={batch}: форма эмбеддинга {reference.shape}, максимальная абсолютная ошибка: {error:.2e}")


if __name__ == "__main__":
    main()

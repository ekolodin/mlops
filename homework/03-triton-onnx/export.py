"""Экспорт MobileNetV3 Small в ONNX (эмбеддинг до классификатора) и сверка с PyTorch при B=1 и B=4."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from check_export import check_export

REPO_ID = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
ARCH = "mobilenetv3_small_100"
HERE = Path(__file__).resolve().parent
WEIGHTS_DIR = HERE / "weights"
ONNX_PATH = HERE / "model_repository/mobilenet_onnx/1/model.onnx"
OPSET = 18


class Embedder(torch.nn.Module):
    """Признаки до классификатора: global avg pool → conv_head 576→1024 → Hardswish."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, pixels):
        features = self.backbone.forward_features(pixels)
        return self.backbone.forward_head(features, pre_logits=True)


def load_encoder():
    """Скачивает веса зафиксированной ревизии и возвращает энкодер в режиме eval()."""
    path = hf_hub_download(REPO_ID, "model.safetensors", revision=REVISION, local_dir=WEIGHTS_DIR)
    backbone = timm.create_model(ARCH, pretrained=False)
    backbone.load_state_dict(load_file(path))
    return Embedder(backbone).eval()


def export(model, path):
    """Экспорт через dynamo с динамической осью батча."""
    # B=2: на примере с B=1 ось батча специализировалась бы в константу.
    sample = torch.randn(2, 3, 224, 224)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (sample,),
        path,
        dynamo=True,
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        dynamic_shapes={"pixels": {0: torch.export.Dim("batch", min=1)}},
        opset_version=OPSET,
        external_data=False,
    )


def describe(path):
    """Печатает opset, IR и формы входа/выхода сохранённого файла."""
    proto = onnx.load(path)
    onnx.checker.check_model(proto)
    dims = lambda v: [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
    print(f"ONNX: opset {proto.opset_import[0].version}, IR {proto.ir_version}")
    for kind, values in (("вход", proto.graph.input), ("выход", proto.graph.output)):
        for value in values:
            print(f"  {kind} {value.name}: {dims(value)}")


def compare(model, path):
    """Один и тот же ONNX-файл против PyTorch на одинаковых входах при B=1 и B=4."""
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    pixels = np.random.default_rng(0).standard_normal((4, 3, 224, 224), dtype=np.float32)
    for batch_size in (1, 4):
        inputs = {"PIXELS": pixels[:batch_size]}
        with torch.inference_mode():
            reference = model(torch.from_numpy(inputs["PIXELS"]))
        max_error = check_export(session, inputs, reference.detach().cpu().numpy())
        print(f"B={batch_size}: выход {tuple(reference.shape)}, максимальная абсолютная ошибка: {max_error:.2e}")


def main():
    torch.manual_seed(0)
    model = load_encoder()
    export(model, ONNX_PATH)
    describe(ONNX_PATH)
    compare(model, ONNX_PATH)


if __name__ == "__main__":
    main()

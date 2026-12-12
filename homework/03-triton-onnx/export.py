from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch

from check_export import check_export

MODEL_ID = "timm/mobilenetv3_small_100.lamb_in1k"
ONNX_PATH = Path("model_repository/embedder-onnx/1/model.onnx")
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"


def main():
    torch.manual_seed(42)

    # num_classes=0 возвращает вектор признаков до классификатора: [B, 1024]
    model = timm.create_model(
        f"hf-hub:{MODEL_ID}@{REVISION}",
        pretrained=True,
        num_classes=0,
    )
    model.eval()

    # Синтетический батч из 2 объектов для экспорта с динамической осью батча
    dummy_input = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    batch_dim = torch.export.Dim("batch", min=1)

    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    onnx_program = torch.onnx.export(
        model,
        (dummy_input,),
        dynamo=True,
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        dynamic_shapes=({0: batch_dim},),
    )
    onnx_program.save(str(ONNX_PATH))

    # Сшиваем веса внутрь одного model.onnx, если экспорт создал внешний .onnx.data
    data_file = Path(f"{ONNX_PATH}.data")
    if data_file.exists():
        proto = onnx.load(str(ONNX_PATH), load_external_data=True)
        onnx.save_model(proto, str(ONNX_PATH), save_as_external_data=False)
        data_file.unlink()

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    for batch_size in (1, 4):
        x = torch.randn(batch_size, 3, 224, 224, dtype=torch.float32)
        with torch.no_grad():
            torch_out = model(x)
        max_error = check_export(
            session,
            {"PIXELS": x.numpy()},
            torch_out.detach().cpu().numpy(),
        )
        print(
            f"B={batch_size} | shape={tuple(torch_out.shape)} | "
            f"Максимальная абсолютная ошибка: {max_error:.2e}"
        )


if __name__ == "__main__":
    main()
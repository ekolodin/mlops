import timm
import torch
import onnxruntime as ort

from check_export import check_export

MODEL_REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
def load_encoder():
    model = timm.create_model(
        f"hf-hub:timm/mobilenetv3_small_100.lamb_in1k@{MODEL_REVISION}",
        pretrained=True,
        num_classes=0,
    )
    return model.eval()

if __name__ == "__main__":
    model = load_encoder()
    pixels = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        embeddings = model(pixels)

    print("Форма эмбеддингов:", tuple(embeddings.shape))

    torch.onnx.export(
        model,
        (pixels,),
        "encoder.onnx",
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        dynamo=True,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=512)},),
        external_data=False,
    )

    session = ort.InferenceSession("encoder.onnx", providers=["CPUExecutionProvider"])
    torch.manual_seed(42)

    for batch_size in (1, 4):
        pixels = torch.randn(batch_size, 3, 224, 224)
        with torch.inference_mode():
            reference = model(pixels).cpu().numpy()

        max_error = check_export(session, {"PIXELS": pixels.numpy()}, reference)
        print(f"B={batch_size}: максимальная абсолютная ошибка = {max_error:.2e}")
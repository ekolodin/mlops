from pathlib import Path
import onnxruntime as ort
import timm
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from thop import profile
from check_export import check_export

MODEL_NAME = "mobilenetv3_small_100.lamb_in1k"
HF_ID = "timm/mobilenetv3_small_100.lamb_in1k"
REVISION = "76b303ec28c466e9df37f4745dfb7aef20ab87ae"
SIZE = 224
ONNX_PATH = Path(__file__).parent / "model_repository" / "embedder-onnx" / "1" / "model.onnx"


class Encoder(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, PIXELS):
        return self.backbone(PIXELS)


def load_encoder():
    path = hf_hub_download(HF_ID, "model.safetensors", revision=REVISION)
    state = {k: v for k, v in load_file(path).items() if not k.startswith("classifier.")}
    backbone = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0)
    backbone.load_state_dict(state, strict=True)
    return Encoder(backbone).eval()


if __name__ == "__main__":
    model = load_encoder()
    flops, params = profile(model, inputs=(torch.randn(1, 3, SIZE, SIZE),), verbose=False)
    print(f"dim=1024, THOP B=1 FLOP={flops:.0f}, params={params:.0f}")

    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.randn(2, 3, SIZE, SIZE),),
        str(ONNX_PATH),
        dynamo=True,
        input_names=["PIXELS"],
        output_names=["EMBEDDING"],
        dynamic_shapes={"PIXELS": {0: "batch"}},
        external_data=False,
    )

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    for b in (1, 4):
        x = torch.randn(b, 3, SIZE, SIZE)
        with torch.no_grad():
            y = model(x)
        err = check_export(session, {"PIXELS": x.numpy()}, y.detach().cpu().numpy())
        print(f"B={b}: max abs error = {err:.2e}")

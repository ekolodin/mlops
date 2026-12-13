import base64
import json
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms


def main():
    url = "http://localhost:18083/v2/models/ensemble"

    with urlopen(f"{url}/ready", timeout=10) as response:
        assert response.status == 200

    encoded = json.loads(Path("inputs.json").read_text())["data"][0]["IMAGE"][0]
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
        pixels = transform(image.convert("RGB")).unsqueeze(0).numpy()

    session = ort.InferenceSession("model_repository/encoder/1/model.onnx",
                                   providers=["CPUExecutionProvider"])
    expected, = session.run(["EMBEDDING"], {"PIXELS": pixels})
    payload = {"inputs": [{"name": "IMAGE", "datatype": "BYTES", "shape": [1, 1],
                           "data": [encoded]}]}

    request = Request(f"{url}/infer", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})

    for _ in range(5):
        with urlopen(request, timeout=30) as response:
            output, = json.load(response)["outputs"]
        assert output["name"] == "EMBEDDING" and output["datatype"] == "FP32"
        assert tuple(output["shape"]) == expected.shape == (1, 1024)
        actual = np.asarray(output["data"], dtype=np.float32).reshape(expected.shape)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)

    print(f"ready=200, shape={expected.shape}, max absolute error={np.abs(actual - expected).max():.8g}")


if __name__ == "__main__":
    main()

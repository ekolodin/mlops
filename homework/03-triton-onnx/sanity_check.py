import base64
import json
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

jpeg = Path("sample.jpg").read_bytes()
transform = transforms.Compose(
    [
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)
image = Image.open(BytesIO(jpeg)).convert("RGB")
pixels = transform(image).unsqueeze(0).numpy()
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
(reference,) = session.run(["EMBEDDING"], {"PIXELS": pixels})

payload = {
    "inputs": [
        {
            "name": "IMAGE",
            "datatype": "BYTES",
            "shape": [1, 1],
            "data": [base64.b64encode(jpeg).decode("ascii")],
        }
    ],
}
request = Request(
    "http://127.0.0.1:8000/v2/models/ensemble/infer",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=30) as response:
    (output,) = json.load(response)["outputs"]

actual = np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])
np.testing.assert_equal(actual.shape, (1, 1024))
np.testing.assert_allclose(actual, reference, rtol=1e-3, atol=1e-4, equal_nan=False)
print(
    f"Форма={actual.shape}, максимальная ошибка={np.max(np.abs(actual - reference)):.2e}"
)

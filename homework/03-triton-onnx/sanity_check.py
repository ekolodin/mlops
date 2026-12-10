import base64
import json
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
import timm
from PIL import Image
from timm.data import resolve_model_data_config, create_transform

model = timm.create_model(
    "mobilenetv3_small_100.lamb_in1k",
    pretrained=False,
    num_classes=0
)

transform = create_transform(
    **resolve_model_data_config(model),
    is_training=False
)

image = Image.open("photo.jpg").convert("RGB")
pixels = transform(image).unsqueeze(0).numpy()

session = ort.InferenceSession(
    "model.onnx",
    providers=["CPUExecutionProvider"]
)

expected = session.run(
    ["EMBEDDING"], {"PIXELS": pixels}
)[0]

with open("photo.jpg", "rb") as f:
    encoded = base64.b64encode(f.read()).decode()

body = {
    "inputs": [{
        "name": "IMAGE_BASE64",
        "shape": [1, 1],
        "datatype": "BYTES",
        "data": [encoded]
    }]
}

request = Request(
    "http://localhost:8000/v2/models/ensemble/infer",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"}
)

with urlopen(request) as response:
    output = json.load(response)["outputs"][0]

actual = np.array(output["data"]).reshape(output["shape"])

assert actual.shape == expected.shape == (1, 1024)
np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

print("Max error:", np.max(np.abs(actual - expected)))
print("Sanity check passed")
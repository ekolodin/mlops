import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image
from timm.data import create_transform, resolve_data_config
from timm.models import get_pretrained_cfg

from export import MODEL_ID, MODEL_PATH


def main():
    parser = argparse.ArgumentParser(
        description="Compare the HTTP ensemble with local preprocessing and ONNX Runtime."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    encoded, = json.loads(Path(__file__).with_name("inputs.json").read_text())["data"][0]["IMAGE_B64"]
    payload = {
        "inputs": [{"name": "IMAGE_B64", "datatype": "BYTES", "shape": [1, 1], "data": [encoded]}],
        "outputs": [{"name": "EMBEDDING"}],
    }
    request = Request(
        args.url.rstrip("/") + "/v2/models/ensemble/infer",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    config = get_pretrained_cfg(MODEL_ID.removeprefix("timm/"))
    transform = create_transform(**resolve_data_config(pretrained_cfg=config.to_dict()))
    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
        pixels = transform(image.convert("RGB")).numpy()

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    expected, = session.run(None, {"PIXELS": pixels[None]})
    max_error = 0.0
    for _ in range(5):
        with urlopen(request, timeout=30) as response:
            output, = json.load(response)["outputs"]
        if (output["name"], output["datatype"], output["shape"]) != ("EMBEDDING", "FP32", [1, 1024]):
            raise ValueError("Unexpected Triton output name, datatype or shape")
        actual = np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])
        if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
            raise ValueError("Non-finite embedding")
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    print(f"5 requests OK, shape={expected.shape}, max_abs_error={max_error:.9g}")


if __name__ == "__main__":
    main()

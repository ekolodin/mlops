from pathlib import Path
import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient
from preprocess import image_to_b64, prepare_image_path

ROOT = Path(__file__).parent
SAMPLE = ROOT / "sample.jpg"
ONNX_PATH = ROOT / "model_repository" / "embedder-onnx" / "1" / "model.onnx"

pixels = prepare_image_path(SAMPLE)
local, = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"]).run(
    None, {"PIXELS": pixels}
)

inp = httpclient.InferInput("IMAGE_B64", [1], "BYTES")
inp.set_data_from_numpy(np.array([image_to_b64(SAMPLE)], dtype=object))
client = httpclient.InferenceServerClient("localhost:8500")
remote = client.infer("ensemble", [inp]).as_numpy("EMBEDDING")

np.testing.assert_allclose(remote, local, rtol=1e-3, atol=1e-4)
print(f"OK shape={remote.shape}, max abs={np.max(np.abs(remote - local)):.2e}")

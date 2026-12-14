import base64
from io import BytesIO
import numpy as np
from PIL import Image
import triton_python_backend_utils as pb_utils

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def prepare_image(encoded):
    raw = encoded if isinstance(encoded, (bytes, bytearray)) else str(encoded).encode()
    with Image.open(BytesIO(base64.b64decode(raw))) as image:
        rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    x = np.asarray(rgb, dtype=np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None]
    return ((x - MEAN) / STD).astype(np.float32)


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            encoded = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()[0]
            pixels = prepare_image(encoded)
            responses.append(
                pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("PIXELS", pixels)])
            )
        return responses

import base64
from io import BytesIO

import numpy as np
import triton_python_backend_utils as pb_utils
from PIL import Image


def preprocess(encoded):
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as source:
        image = source.convert("RGB")
    w, h = image.size
    size = (256, 256 * h // w) if w <= h else (256 * w // h, 256)
    image = image.resize(size, Image.Resampling.BICUBIC)
    x, y = (round((side - 224) / 2) for side in size)
    pixels = np.asarray(image.crop((x, y, x + 224, y + 224)), dtype=np.float32) / 255
    pixels -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    pixels /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return pixels.transpose(2, 0, 1)


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                images = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy()
                batch = np.ascontiguousarray(np.stack([preprocess(item) for item in images[:, 0]]))
                response = pb_utils.InferenceResponse([pb_utils.Tensor("PIXELS", batch)])
            except Exception as exc:
                response = pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
            responses.append(response)
        return responses

from base64 import b64decode
from io import BytesIO

import numpy as np
import triton_python_backend_utils as pb_utils
from PIL import Image


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(encoded):
    with Image.open(BytesIO(b64decode(encoded))) as image:
        image = image.convert("RGB")

    w, h = image.size
    size = (256 * w // min(w, h), 256 * h // min(w, h))
    image = image.resize(size, Image.Resampling.BICUBIC)
    x = round((image.width - 224) / 2)
    y = round((image.height - 224) / 2)
    image = image.crop((x, y, x + 224, y + 224))

    pixels = np.asarray(image, dtype=np.float32) / 255
    pixels = (pixels - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            image = pb_utils.get_input_tensor_by_name(request, "IMAGE")
            pixels = preprocess(image.as_numpy().item())
            output = pb_utils.Tensor("PIXELS", pixels)
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses

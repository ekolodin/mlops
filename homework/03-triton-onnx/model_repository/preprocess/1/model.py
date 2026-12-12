import base64
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError
import triton_python_backend_utils as pb_utils

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prepare_image(encoded):
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
        rgb = image.convert("RGB")
    width, height = rgb.size
    scale = 256 / min(width, height)
    size = (256, int(height * scale)) if width <= height else (int(width * scale), 256)
    rgb = rgb.resize(size, Image.Resampling.BICUBIC)
    left = int(round((rgb.width - 224) / 2.0))
    top = int(round((rgb.height - 224) / 2.0))
    rgb = rgb.crop((left, top, left + 224, top + 224))
    pixels = (np.asarray(rgb, dtype=np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            encoded = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()[0]
            try:
                output = pb_utils.Tensor("PIXELS", prepare_image(encoded))
                response = pb_utils.InferenceResponse(output_tensors=[output])
            except (ValueError, UnidentifiedImageError, OSError) as exc:
                response = pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
            responses.append(response)
        return responses

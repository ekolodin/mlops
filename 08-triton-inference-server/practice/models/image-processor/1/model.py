"""Python-бэкенд Triton. Один элемент IMAGE_B64 содержит одну фотографию."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError
import triton_python_backend_utils as pb_utils


def prepare_image(encoded):
    """Декодировать JPEG и вернуть RGB-тензор [1, 3, 256, 256] в диапазоне [-1, 1]."""
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
        rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    pixels = np.asarray(rgb, dtype=np.float32) / 127.5 - 1
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


class TritonPythonModel:
    def execute(self, requests):
        """Вернуть по одному ответу на запрос в том же порядке."""
        responses = []
        for request in requests:
            encoded = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()[0]
            try:
                pixels = prepare_image(encoded)
                output = pb_utils.Tensor("PREPROCESSED_IMAGE", pixels)
                response = pb_utils.InferenceResponse(output_tensors=[output])
            except (ValueError, UnidentifiedImageError, OSError) as exc:
                response = pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
            responses.append(response)
        return responses

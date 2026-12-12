"""Python-бэкенд Triton: base64 JPEG -> нормализованный тензор ImageNet [B, 3, 224, 224]."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError
import triton_python_backend_utils as pb_utils

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prepare_image(encoded) -> np.ndarray:
    if isinstance(encoded, bytes):
        encoded = encoded.decode("utf-8")
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
        rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        left = (256 - 224) // 2
        rgb = rgb.crop((left, left, left + 224, left + 224))
    pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    pixels = (pixels - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            batch = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()
            try:
                tensors = [prepare_image(row[0]) for row in batch]
                pixels = np.stack(tensors, axis=0).astype(np.float32)
                output = pb_utils.Tensor("PIXELS", pixels)
                responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
            except (ValueError, UnidentifiedImageError, OSError) as exc:
                responses.append(
                    pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
                )
        return responses

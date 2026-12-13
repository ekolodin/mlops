"""Преобразование изображений из base64 во вход MobileNetV3."""

import base64
from io import BytesIO

import numpy as np
import triton_python_backend_utils as pb_utils
from PIL import Image

RESIZE_SIZE = 256
CROP_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess(encoded_image):
    image_bytes = base64.b64decode(encoded_image, validate=True)
    with Image.open(BytesIO(image_bytes)) as source:
        image = source.convert("RGB")
    width, height = image.size
    scale_from = min(width, height)
    resized = image.resize(
        (width * RESIZE_SIZE // scale_from, height * RESIZE_SIZE // scale_from),
        Image.Resampling.BICUBIC,
    )
    left = round((resized.width - CROP_SIZE) / 2)
    top = round((resized.height - CROP_SIZE) / 2)
    crop = resized.crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
    pixels = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
    return (pixels - MEAN) / STD


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            images = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()
            try:
                pixels = np.stack([preprocess(image) for image in images[:, 0]])
            except (ValueError, OSError, Image.DecompressionBombError):
                error = pb_utils.TritonError(
                    "Invalid image in IMAGE_B64", pb_utils.TritonError.INVALID_ARG
                )
                responses.append(pb_utils.InferenceResponse(error=error))
                continue
            tensor = pb_utils.Tensor("PIXELS", np.ascontiguousarray(pixels))
            responses.append(pb_utils.InferenceResponse(output_tensors=[tensor]))
        return responses

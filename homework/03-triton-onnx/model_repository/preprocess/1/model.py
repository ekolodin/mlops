import base64
from io import BytesIO

import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_PIXELS = 20_000_000


def prepare_image(encoded):
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
        if image.format != "JPEG":
            raise ValueError("Expected a base64-encoded JPEG")
        width, height = image.size
        short_edge = min(width, height)
        size = (256 * width // short_edge, 256 * height // short_edge)
        if max(width * height, size[0] * size[1]) > MAX_PIXELS:
            raise ValueError("Image exceeds the decoded or resized pixel limit")
        rgb = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
        left = round((rgb.width - 224) / 2)
        top = round((rgb.height - 224) / 2)
        cropped = rgb.crop((left, top, left + 224, top + 224))
    pixels = (np.asarray(cropped, dtype=np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


class TritonPythonModel:
    def execute(self, requests):
        import triton_python_backend_utils as pb_utils

        responses = []
        for request in requests:
            images = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()
            try:
                pixels = np.stack([prepare_image(encoded) for encoded in images[:, 0]])
                output = pb_utils.Tensor("PIXELS", pixels)
                response = pb_utils.InferenceResponse(output_tensors=[output])
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                error = pb_utils.TritonError(str(exc), pb_utils.TritonError.INVALID_ARG)
                response = pb_utils.InferenceResponse(error=error)
            responses.append(response)
        return responses

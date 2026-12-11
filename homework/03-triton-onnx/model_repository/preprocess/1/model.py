import base64
from io import BytesIO

import numpy as np
from PIL import Image
import triton_python_backend_utils as pb_utils


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(encoded_image):
    image_bytes = base64.b64decode(encoded_image, validate=True)

    with Image.open(BytesIO(image_bytes)) as source:
        image = source.convert("RGB")

    width, height = image.size
    short_side = min(width, height)
    resized_width = width * 256 // short_side
    resized_height = height * 256 // short_side
    image = image.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.BICUBIC,
    )

    left = round((resized_width - 224) / 2)
    top = round((resized_height - 224) / 2)
    image = image.crop((left, top, left + 224, top + 224))

    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - MEAN) / STD
    return pixels.transpose(2, 0, 1)


class TritonPythonModel:
    def execute(self, requests):
        responses = []

        for request in requests:
            try:
                tensor = pb_utils.get_input_tensor_by_name(request, "IMAGE_BASE64")
                encoded_images = tensor.as_numpy().reshape(-1)
                batch = np.stack([preprocess_image(item) for item in encoded_images])
                output = pb_utils.Tensor("PIXELS", np.ascontiguousarray(batch))
                response = pb_utils.InferenceResponse(output_tensors=[output])
            except (ValueError, OSError) as error:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(f"Ошибка обработки изображения: {error}")
                )

            responses.append(response)

        return responses
"""Python-бэкенд: base64-строка изображения → тензор PIXELS для энкодера."""

import numpy as np
import triton_python_backend_utils as pb_utils
from image_transforms import decode_image, to_pixels


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            # Форма [b, 1]: b объектов в запросе, в каждом одна строка.
            images = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()
            try:
                pixels = np.stack([to_pixels(decode_image(item[0])) for item in images])
            except ValueError as error:
                error = pb_utils.TritonError(str(error), pb_utils.TritonError.INVALID_ARG)
                responses.append(pb_utils.InferenceResponse(error=error))
                continue
            output = pb_utils.Tensor("PIXELS", pixels.astype(np.float32))
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses

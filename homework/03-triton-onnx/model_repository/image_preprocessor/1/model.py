import numpy as np
from PIL import Image
import triton_python_backend_utils as pb_utils

from .preprocess import preprocess_image


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            images = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()
            try:
                pixels = np.stack([preprocess_image(image) for image in images[:, 0]])
                output = pb_utils.Tensor("PIXELS", pixels)
                response = pb_utils.InferenceResponse(output_tensors=[output])
            except (ValueError, OSError, Image.DecompressionBombError) as error:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(f"Invalid base64 JPEG: {error}", pb_utils.TritonError.INVALID_ARG)
                )
            responses.append(response)
        return responses

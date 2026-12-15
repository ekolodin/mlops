"""Python-бэкенд Triton: IMAGE_B64 [N,1] -> PIXELS [N,3,224,224] (N - размер батча запроса)."""

import numpy as np
import triton_python_backend_utils as pb_utils
from PIL import Image
from preprocessing import prepare_image

# Всё, что клиент может прислать неверного: плохой base64/формат (ValueError, UnidentifiedImageError -> OSError),
# обрезанный файл (OSError), PNG с битой CRC (Pillow бросает SyntaxError), "бомба" по числу пикселей.
BAD_INPUT = (ValueError, OSError, SyntaxError, Image.DecompressionBombError)


class TritonPythonModel:
    def execute(self, requests):
        """Один ответ на запрос в том же порядке; неверный вход -> ответ с ошибкой, процесс не падает."""
        responses = []
        for request in requests:
            encoded = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()
            try:
                pixels = np.concatenate([prepare_image(item) for item in encoded.reshape(-1)])
                responses.append(pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("PIXELS", pixels)]))
            except BAD_INPUT as exc:
                message = f"Invalid image input: {type(exc).__name__}: {exc}"
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(message)))
        return responses

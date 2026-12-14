"""Python-бэкенд Triton, передающий тензоры процессу MLX на Mac."""

from io import BytesIO
import json
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        """Прочитать адрес MLX и проверить, что модель уже загружена на Mac."""
        config = json.loads(args["model_config"])
        self.server_url = config["parameters"]["server_url"]["string_value"]
        with urlopen(f"{self.server_url}/health", timeout=10) as response:
            response.read()

    def execute(self, requests):
        """Вернуть по одному эмбеддингу или ошибке на каждый запрос Triton."""
        responses = []
        for request in requests:
            pixels = pb_utils.get_input_tensor_by_name(request, "pixel_values").as_numpy()
            payload = BytesIO()
            np.save(payload, pixels, allow_pickle=False)
            http_request = Request(
                f"{self.server_url}/infer",
                data=payload.getvalue(),
                headers={"Content-Type": "application/octet-stream"},
            )
            try:
                with urlopen(http_request, timeout=120) as reply:
                    embedding = np.load(BytesIO(reply.read()), allow_pickle=False)
                if embedding.shape != (pixels.shape[0], 768):
                    raise ValueError(f"Неожиданная форма ответа MLX: {embedding.shape}")
                if embedding.dtype != np.float32 or not np.isfinite(embedding).all():
                    raise ValueError("MLX должен вернуть конечные значения FP32")
                output = pb_utils.Tensor("image_embeds", embedding)
                response = pb_utils.InferenceResponse(output_tensors=[output])
            except (URLError, OSError, ValueError, EOFError) as error:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(f"Ошибка обращения к MLX: {error}")
                )
            responses.append(response)
        return responses

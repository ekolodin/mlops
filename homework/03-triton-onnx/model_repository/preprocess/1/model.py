"""Triton Python backend: decode and normalize batched image bytes."""

from __future__ import annotations

import os
import sys

import triton_python_backend_utils as pb_utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import preprocess_batch  # noqa: E402


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                raw = pb_utils.get_input_tensor_by_name(request, "IMAGE_BYTES").as_numpy()
                if raw.ndim != 2 or raw.shape[1] != 1:
                    raise ValueError(f"Ожидали форму [B, 1] для IMAGE_BYTES, получено {raw.shape}")
                images = [bytes(value) for value in raw.reshape(-1)]
                pixels = preprocess_batch(images)
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[pb_utils.Tensor("PIXELS", pixels)]
                    )
                )
            except Exception as exc:
                responses.append(
                    pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
                )
        return responses

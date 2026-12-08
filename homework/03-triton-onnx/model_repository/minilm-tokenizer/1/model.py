"""Python-бэкенд Triton: одна строка TEXT -> TOKEN_IDS и ATTENTION_MASK формы [1, L]."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import triton_python_backend_utils as pb_utils

MAX_LENGTH = 256


class TritonPythonModel:
    def initialize(self, args):
        path = Path(args["model_repository"]) / args["model_version"] / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(path))
        # В tokenizer.json записано дополнение до 128; для одной строки оно не нужно.
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(MAX_LENGTH)

    def execute(self, requests):
        """Вернуть по одному ответу на запрос в том же порядке."""
        responses = []
        for request in requests:
            raw = pb_utils.get_input_tensor_by_name(request, "TEXT").as_numpy().reshape(-1)[0]
            try:
                text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                encoding = self.tokenizer.encode(text)
                ids = np.asarray([encoding.ids], dtype=np.int64)
                mask = np.asarray([encoding.attention_mask], dtype=np.int64)
                response = pb_utils.InferenceResponse(output_tensors=[
                    pb_utils.Tensor("TOKEN_IDS", ids),
                    pb_utils.Tensor("ATTENTION_MASK", mask),
                ])
            except (UnicodeDecodeError, ValueError) as exc:
                response = pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
            responses.append(response)
        return responses

"""Python-бэкенд Triton: строка текста → TOKEN_IDS и ATTENTION_MASK для MiniLM.

Один элемент TEXT содержит одну строку. Токенизатор (tokenizer.json) сохраняет
export.py из той же ревизии модели. Как и в sentence-transformers, длина
обрезается до 256 токенов, [CLS] и [SEP] добавляются, padding не нужен.
"""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import triton_python_backend_utils as pb_utils

MAX_LENGTH = 256


class TritonPythonModel:
    def initialize(self, args):
        path = Path(__file__).parent / "tokenizer" / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(path))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)

    def tokenize(self, text):
        encoding = self.tokenizer.encode(text)
        token_ids = np.asarray([encoding.ids], dtype=np.int64)
        attention_mask = np.asarray([encoding.attention_mask], dtype=np.int64)
        return token_ids, attention_mask

    def execute(self, requests):
        """Вернуть по одному ответу на запрос в том же порядке."""
        responses = []
        for request in requests:
            raw = pb_utils.get_input_tensor_by_name(request, "TEXT").as_numpy().reshape(-1)[0]
            try:
                text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                token_ids, attention_mask = self.tokenize(text)
                response = pb_utils.InferenceResponse(output_tensors=[
                    pb_utils.Tensor("TOKEN_IDS", token_ids),
                    pb_utils.Tensor("ATTENTION_MASK", attention_mask),
                ])
            except (UnicodeDecodeError, ValueError) as exc:
                response = pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
            responses.append(response)
        return responses

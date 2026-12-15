from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

from tokenizers import Tokenizer


class TritonPythonModel:

    def initialize(self, args):
        """Загрузка токенизатора при запуске модели."""

        tokenizer_path = Path(__file__).with_name("tokenizer.json")

        self.tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

    def execute(self, requests):
        """Обработка входящих запросов."""

        responses = []

        for request in requests:

            input_tensor = pb_utils.get_input_tensor_by_name(
                request, "TEXT"
            )
            raw_texts = input_tensor.as_numpy()
            # Декодируем текст
            texts = [
                text.decode("utf-8")
                for text in raw_texts[:, 0]
            ]
            encoded = self.tokenizer.encode_batch(texts)

            # Получаем идентификаторы токенов
            input_ids = np.array(
                [item.ids for item in encoded],
                dtype=np.int64
            )
            attention_mask = np.array(
                [item.attention_mask for item in encoded],
                dtype=np.int64
            )

            ids_tensor = pb_utils.Tensor(
                "TOKEN_IDS", input_ids
            )

            mask_tensor = pb_utils.Tensor(
                "ATTENTION_MASK", attention_mask
            )

            response = pb_utils.InferenceResponse(
                output_tensors=[ids_tensor, mask_tensor]
            )

            responses.append(response)

        return responses
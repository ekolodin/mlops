"""Python-бэкенд Triton: строки → TOKEN_IDS, ATTENTION_MASK для энкодера MiniLM.

Токенизатор сохраняет export.py в каталог tokenizer/ рядом с этим файлом.
Параметры токенизации совпадают с export.py и sanity_check.py.
"""

import os

import numpy as np
import triton_python_backend_utils as pb_utils
from transformers import AutoTokenizer

MAX_SEQ_LEN = 256


class TritonPythonModel:
    def initialize(self, args):
        path = os.path.join(args["model_repository"], args["model_version"], "tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(path)

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                raw = pb_utils.get_input_tensor_by_name(request, "TEXT").as_numpy()  # [B, 1], dtype=object
                texts = [t.decode("utf-8") if isinstance(t, bytes) else str(t) for t in raw.reshape(-1)]
                tokens = self.tokenizer(texts, padding=True, truncation=True,
                                        max_length=MAX_SEQ_LEN, return_tensors="np")
                responses.append(pb_utils.InferenceResponse(output_tensors=[
                    pb_utils.Tensor("TOKEN_IDS", tokens["input_ids"].astype(np.int64)),
                    pb_utils.Tensor("ATTENTION_MASK", tokens["attention_mask"].astype(np.int64)),
                ]))
            except Exception as exc:  # ошибка одного запроса не должна ронять остальные
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(f"preprocess: {exc}")))
        return responses

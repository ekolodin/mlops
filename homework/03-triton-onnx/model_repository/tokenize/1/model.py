from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.tokenizer = Tokenizer.from_file(str(Path(__file__).with_name("tokenizer.json")))
        self.tokenizer.enable_truncation(max_length=32)
        self.tokenizer.enable_padding(length=32, pad_id=0, pad_token="[PAD]")

    def execute(self, requests):
        responses = []
        for request in requests:
            values = pb_utils.get_input_tensor_by_name(request, "TEXT").as_numpy().reshape(-1)
            texts = [value.decode("utf-8") for value in values]
            encoded = self.tokenizer.encode_batch(texts)
            token_ids = np.array([item.ids for item in encoded], dtype=np.int64)
            mask = np.array([item.attention_mask for item in encoded], dtype=np.int64)
            responses.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("TOKEN_IDS", token_ids),
                pb_utils.Tensor("ATTENTION_MASK", mask),
            ]))
        return responses

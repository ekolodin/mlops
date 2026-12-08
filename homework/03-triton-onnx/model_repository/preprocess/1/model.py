from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import triton_python_backend_utils as pb


class TritonPythonModel:
    def initialize(self, args):
        self.tokenizer = Tokenizer.from_file(str(Path(__file__).with_name("tokenizer.json")))

    def execute(self, requests):
        responses = []
        for request in requests:
            values = pb.get_input_tensor_by_name(request, "TEXT").as_numpy()
            try:
                texts = [value.decode("utf-8") for value in values[:, 0]]
                encodings = self.tokenizer.encode_batch(texts)
                outputs = [
                    pb.Tensor("TOKEN_IDS", np.array([e.ids for e in encodings], dtype=np.int64)),
                    pb.Tensor("ATTENTION_MASK", np.array([e.attention_mask for e in encodings], dtype=np.int64)),
                ]
                responses.append(pb.InferenceResponse(output_tensors=outputs))
            except UnicodeDecodeError as error:
                responses.append(pb.InferenceResponse(error=pb.TritonError(str(error), pb.TritonError.INVALID_ARG)))
        return responses

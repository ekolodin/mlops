import os
import numpy as np
import triton_python_backend_utils as pb_utils
from tokenizers import Tokenizer


class TritonPythonModel:
    def initialize(self, args):
        model_dir = os.path.join(args["model_repository"], str(args["model_version"]))
        tok_path = os.path.join(model_dir, "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=64)

    def execute(self, requests):
        responses = []
        for req in requests:
            text_in = pb_utils.get_input_tensor_by_name(req, "TEXT")
            arr = text_in.as_numpy()
            texts = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr.flatten()]

            encs = self.tokenizer.encode_batch(texts)
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention = np.array([e.attention_mask for e in encs], dtype=np.int64)

            responses.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("INPUT_IDS", input_ids),
                pb_utils.Tensor("ATTENTION_MASK", attention),
            ]))
        return responses

    def finalize(self):
        pass

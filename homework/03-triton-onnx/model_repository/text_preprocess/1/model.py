"""Python backend: raw UTF-8 TEXT [B,1] -> two INT64 [B,128] tensors."""

from pathlib import Path

import triton_python_backend_utils as pb_utils

from preprocessing import TextPreprocessor


class TritonPythonModel:
    def initialize(self, args):
        version_dir = Path(__file__).resolve().parent
        self.preprocess = TextPreprocessor(version_dir / "tokenizer")

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                value = pb_utils.get_input_tensor_by_name(request, "TEXT").as_numpy()
                if value.ndim != 2 or value.shape[1] != 1:
                    raise ValueError(f"TEXT must have shape [B,1], received {value.shape}")
                texts = []
                for item in value[:, 0]:
                    if isinstance(item, bytes):
                        texts.append(item.decode("utf-8", errors="strict"))
                    elif isinstance(item, str):
                        texts.append(item)
                    else:
                        raise ValueError("TEXT must contain UTF-8 strings")
                tensors = self.preprocess(texts)
                responses.append(pb_utils.InferenceResponse(output_tensors=[
                    pb_utils.Tensor(name, data) for name, data in tensors.items()
                ]))
            except Exception as exc:
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(str(exc))
                ))
        return responses

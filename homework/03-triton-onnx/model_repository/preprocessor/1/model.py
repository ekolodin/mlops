import numpy as np
import triton_python_backend_utils as pb_utils

from preprocess import preprocess


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                encoded = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()[0]
                pixels = preprocess(encoded)
                responses.append(pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("PIXELS", pixels)]))
            except Exception as error:
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(str(error))))
        return responses

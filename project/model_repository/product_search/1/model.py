"""Модель Triton: принимает вектор и возвращает пять ID снимков."""

import json
import os
from pathlib import Path

import triton_python_backend_utils as pb_utils

from product_search.serving import IndexService


class TritonPythonModel:
    def initialize(self, args):
        config = json.loads(args["model_config"])
        input_config = pb_utils.get_input_config_by_name(config, "EMBEDDING")
        dimension = input_config["dims"][0]
        self.service = IndexService(Path(os.environ.get("INDEX_DIR", "/index")), dimension)
        pb_utils.Logger.log_info(
            f"Loaded FAISS once: {self.service.index.ntotal} vectors, "
            f"D={dimension}, sha256={self.service.manifest['index_sha256']}"
        )

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                tensor = pb_utils.get_input_tensor_by_name(request, "EMBEDDING")
                if tensor is None:
                    raise ValueError("Missing EMBEDDING input")
                ids = self.service.infer(tensor.as_numpy())
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[pb_utils.Tensor("NEIGHBOR_IDS", ids)]
                ))
            except ValueError as error:
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(
                    str(error), pb_utils.TritonError.INVALID_ARG
                )))
        return responses

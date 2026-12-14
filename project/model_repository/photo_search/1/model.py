"""Triton Python backend for exact nearest-neighbor search."""

import json

import faiss
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        config = json.loads(args["model_config"])
        self.dimension = int(pb_utils.get_input_config_by_name(config, "EMBEDDING")["dims"][0])
        self.neighbor_count = int(
            pb_utils.get_output_config_by_name(config, "NEIGHBOR_IDS")["dims"][0]
        )
        index_path = config["parameters"]["index_path"]["string_value"]
        self.index = faiss.read_index(index_path)
        if (
            not isinstance(self.index, faiss.IndexIDMap2)
            or self.index.metric_type != faiss.METRIC_INNER_PRODUCT
            or self.index.d != self.dimension
            or self.index.ntotal < self.neighbor_count
        ):
            raise pb_utils.TritonModelException(f"Incompatible FAISS index: {index_path}")

    def execute(self, requests):
        responses = []
        for request in requests:
            vector = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
            if not np.isfinite(vector).all():
                error = pb_utils.TritonError(
                    "EMBEDDING must be finite", pb_utils.TritonError.INVALID_ARG
                )
                responses.append(pb_utils.InferenceResponse(error=error))
                continue

            _, ids = self.index.search(vector.reshape(1, self.dimension), self.neighbor_count)
            tensor = pb_utils.Tensor("NEIGHBOR_IDS", ids[0])
            responses.append(pb_utils.InferenceResponse(output_tensors=[tensor]))
        return responses

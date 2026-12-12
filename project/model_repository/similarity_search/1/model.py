import json
import os
from pathlib import Path

import faiss
import numpy as np
import triton_python_backend_utils as pb_utils

EMBEDDING_DIMENSION = 384
NEIGHBOR_COUNT = 5


class TritonPythonModel:
    def initialize(self, args):
        artifact_dir = Path(os.environ.get("ARTIFACT_DIR", "/artifacts"))
        manifest_path = artifact_dir / "manifest.json"
        index_path = artifact_dir / "index.faiss"
        if not manifest_path.exists() or not index_path.exists():
            raise FileNotFoundError(
                f"Required artifacts are missing from {artifact_dir}"
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        index_metadata = manifest["index"]
        if index_metadata["dimension"] != EMBEDDING_DIMENSION:
            raise ValueError("Manifest embedding dimension does not match model contract")
        if index_metadata["neighbor_count"] != NEIGHBOR_COUNT:
            raise ValueError("Manifest neighbor count does not match model contract")

        self.index = faiss.read_index(str(index_path))
        if self.index.d != EMBEDDING_DIMENSION:
            raise ValueError("FAISS index dimension does not match model contract")
        if self.index.ntotal < NEIGHBOR_COUNT:
            raise ValueError("FAISS index has fewer than five objects")
        if self.index.ntotal != index_metadata["vector_count"]:
            raise ValueError("FAISS vector count does not match manifest")

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                tensor = pb_utils.get_input_tensor_by_name(request, "EMBEDDING")
                if tensor is None:
                    raise ValueError("Missing EMBEDDING input")
                embedding = tensor.as_numpy()
                if embedding.shape != (EMBEDDING_DIMENSION,):
                    raise ValueError(
                        f"EMBEDDING must have shape ({EMBEDDING_DIMENSION},), "
                        f"got {embedding.shape}"
                    )
                if embedding.dtype != np.float32:
                    raise ValueError(f"EMBEDDING must be FP32, got {embedding.dtype}")
                if not np.isfinite(embedding).all():
                    raise ValueError("EMBEDDING contains NaN or infinite values")

                query = np.ascontiguousarray(embedding.reshape(1, -1))
                faiss.normalize_L2(query)
                _, neighbor_ids = self.index.search(query, NEIGHBOR_COUNT)
                output = pb_utils.Tensor(
                    "NEIGHBOR_IDS", neighbor_ids[0].astype(np.int64, copy=False)
                )
                responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
            except Exception as error:
                responses.append(
                    pb_utils.InferenceResponse(error=pb_utils.TritonError(str(error)))
                )
        return responses

    def finalize(self):
        self.index = None

from pathlib import Path

import faiss
import triton_python_backend_utils as pb_utils

# Индекс лежит в data рядом с каталогом models, и локально, и в контейнере
INDEX = Path(__file__).resolve().parents[3] / "data" / "news.faiss"


class TritonPythonModel:
    def initialize(self, args):
        self.index = faiss.read_index(str(INDEX))

    def execute(self, requests):
        responses = []
        for request in requests:
            vector = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
            _, ids = self.index.search(vector.reshape(1, -1), 5)
            output = pb_utils.Tensor("NEIGHBOR_IDS", ids[0])
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses

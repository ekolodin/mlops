import faiss
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.index = faiss.read_index("/catalog.faiss")
        if self.index.d != 384 or self.index.ntotal < 5:
            raise ValueError("Expected a 384-dimensional index with at least five entries")

    def execute(self, requests):
        responses = []
        for request in requests:
            embedding = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
            _, ids = self.index.search(embedding.reshape(1, -1), 5)
            output = pb_utils.Tensor("NEIGHBOR_IDS", ids[0])
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses

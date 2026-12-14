"""Python-бэкенд Triton: поиск пяти ближайших заголовков в индексе FAISS.

Индекс читается один раз в ``initialize`` при загрузке модели и дальше
используется для всех запросов. Эмбеддинги здесь не вычисляются: клиент
присылает готовый вектор.
"""

import json
import time

import faiss
import numpy as np
import triton_python_backend_utils as pb_utils

TOP_K = 5


class TritonPythonModel:
    def initialize(self, args):
        config = json.loads(args["model_config"])
        params = {key: value["string_value"] for key, value in config["parameters"].items()}
        self.logger = pb_utils.Logger

        self.dim = int(config["input"][0]["dims"][0])
        faiss.omp_set_num_threads(int(params.get("faiss_threads", "1")))

        index_path = params["index_path"]
        started = time.perf_counter()
        self.index = faiss.read_index(index_path)
        seconds = time.perf_counter() - started

        if self.index.d != self.dim:
            raise pb_utils.TritonModelException(
                f"Размерность индекса {self.index.d} не совпадает со входом модели {self.dim}"
            )
        if self.index.ntotal < TOP_K:
            raise pb_utils.TritonModelException(
                f"В индексе {self.index.ntotal} векторов, нужно не меньше {TOP_K}"
            )
        self.logger.log_info(
            f"faiss_search: загружен {index_path}: {self.index.ntotal} векторов, "
            f"размерность {self.index.d}, за {seconds:.2f} с"
        )

    def _read_vector(self, request):
        """Проверить вход и вернуть вектор [1, D] единичной длины."""
        vector = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
        if vector.shape != (self.dim,):
            raise ValueError(f"EMBEDDING должен иметь форму [{self.dim}], получено {list(vector.shape)}")
        vector = vector.astype(np.float32, copy=False)
        if not np.all(np.isfinite(vector)):
            raise ValueError("EMBEDDING содержит NaN или бесконечность")
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError("EMBEDDING — нулевой вектор, косинус не определён")
        # Клиент уже нормирует вектор; повторная нормировка ничего не меняет,
        # но защищает косинусную меру от ненормированного входа.
        return (vector / norm).reshape(1, -1)

    def execute(self, requests):
        """Вернуть по одному ответу на запрос в том же порядке."""
        responses = [None] * len(requests)
        vectors, positions = [], []
        for position, request in enumerate(requests):
            try:
                vectors.append(self._read_vector(request))
                positions.append(position)
            except ValueError as exc:
                responses[position] = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(str(exc), pb_utils.TritonError.INVALID_ARG)
                )

        if vectors:
            # Корректные запросы одного вызова ищем одной матричной операцией.
            scores, ids = self.index.search(np.vstack(vectors), TOP_K)
            for row, position in enumerate(positions):
                outputs = [
                    pb_utils.Tensor("NEIGHBOR_IDS", ids[row].astype(np.int64)),
                    pb_utils.Tensor("SCORES", scores[row].astype(np.float32)),
                ]
                responses[position] = pb_utils.InferenceResponse(output_tensors=outputs)
        return responses

    def finalize(self):
        self.index = None

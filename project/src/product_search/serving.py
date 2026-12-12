"""Однократная загрузка индекса и проверка входного вектора."""

import json
from pathlib import Path

import faiss
import numpy as np

from product_search.data import sha256
from product_search.search import read_index, search, validate_ids


class IndexService:
    def __init__(self, folder: Path, dimension: int):
        folder = Path(folder)
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if sha256(folder / "index.faiss") != self.manifest["index_sha256"]:
            raise ValueError("Index checksum mismatch")
        self.index = read_index(folder / "index.faiss")
        if self.index.d != dimension or dimension != self.manifest["dimension"]:
            raise ValueError("Index and model configuration dimensions differ")
        if self.index.ntotal != self.manifest["count"] or self.index.ntotal < 5:
            raise ValueError("Index count mismatch or fewer than five entries")
        validate_ids(faiss.vector_to_array(self.index.id_map), self.index.ntotal)
        if self.index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("Expected an inner-product index")
        faiss.omp_set_num_threads(4)

    def infer(self, vector: np.ndarray) -> np.ndarray:
        if vector.dtype != np.float32 or vector.shape != (self.index.d,):
            raise ValueError(f"EMBEDDING must be FP32[{self.index.d}]")
        _, ids = search(self.index, vector.reshape(1, -1), k=5)
        return ids[0]

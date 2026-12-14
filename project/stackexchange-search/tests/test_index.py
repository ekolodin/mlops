"""Сохранённый индекс FAISS: загружается, содержит весь каталог, ищет по косинусу."""

import faiss
import numpy as np
import pytest

from common import CATALOG_SIZE, EMBEDDING_DIM, INDEX_PATH, TOP_K, sha256_file


@pytest.fixture(scope="module")
def index():
    return faiss.read_index(str(INDEX_PATH))


def test_index_size_and_ids(index, catalog, index_meta):
    assert index.ntotal == CATALOG_SIZE
    assert index.d == EMBEDDING_DIM
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    stored = faiss.vector_to_array(index.id_map)
    assert np.unique(stored).size == CATALOG_SIZE
    assert all(int(item_id) in catalog for item_id in stored)
    assert index_meta["index"]["ntotal"] == CATALOG_SIZE


def test_index_file_matches_meta(index_meta):
    assert sha256_file(INDEX_PATH) == index_meta["index"]["sha256"]


def test_local_search_by_cosine(index, catalog, encoder):
    """Вектор заголовка находит сам себя с косинусом 1, и соседи упорядочены по убыванию."""
    item_id = int(faiss.vector_to_array(index.id_map)[123])
    vector = encoder.encode([catalog[item_id]])
    scores, ids = index.search(vector, TOP_K)
    assert ids[0][0] == item_id
    assert scores[0][0] == pytest.approx(1.0, abs=1e-4)
    assert np.all(np.diff(scores[0]) <= 1e-6)
    # Косинус, посчитанный вручную по восстановленному вектору, совпадает с ответом FAISS.
    neighbor = index.reconstruct(int(ids[0][1]))
    assert float(vector[0] @ neighbor) == pytest.approx(float(scores[0][1]), abs=1e-5)

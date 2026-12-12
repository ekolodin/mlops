"""Проверки точного поиска на малых векторах с известными ответами."""

import numpy as np
import pytest

from product_search.evaluation import hit_at_k
from product_search.search import create_index, read_index, save_index, search


def example_index():
    vectors = np.array([
        [1, 0], [0.8, 0.6], [0, 1], [-0.8, 0.6], [-1, 0],
    ], dtype=np.float32)
    ids = np.array([90, 7, 300, 42, 15], dtype=np.int64)
    return create_index(vectors, ids)


def test_known_cosine_order_and_persistent_ids(tmp_path):
    index = example_index()
    query = np.array([[1, 0]], dtype=np.float32)
    scores, ids = search(index, query)
    np.testing.assert_array_equal(ids, [[90, 7, 300, 42, 15]])
    np.testing.assert_allclose(scores, [[1, 0.8, 0, -0.8, -1]], atol=1e-6)
    path = tmp_path / "индекс.faiss"
    save_index(index, path)
    restored_scores, restored_ids = search(read_index(path), query)
    np.testing.assert_array_equal(restored_ids, ids)
    np.testing.assert_allclose(restored_scores, scores, atol=1e-6)


def test_invalid_dimension_does_not_break_next_search():
    index = example_index()
    with pytest.raises(ValueError, match="dimension"):
        search(index, np.array([[1, 0, 0]], dtype=np.float32))
    _, ids = search(index, np.array([[0, 1]], dtype=np.float32))
    assert ids[0, 0] == 300


def test_duplicate_catalog_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        create_index(np.eye(2, dtype=np.float32), np.array([7, 7], dtype=np.int64))


def test_unnormalized_vectors_are_rejected():
    with pytest.raises(ValueError, match="unit"):
        search(example_index(), np.array([[2, 0]], dtype=np.float32))


def test_hit_at_5_counts_queries_not_number_of_relevant_images():
    neighbors = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=np.int64)
    assert hit_at_k(neighbors, [{2, 3, 4}, {99}]) == 0.5
    assert hit_at_k(neighbors, [{1}, {10}]) == 1.0
    assert hit_at_k(neighbors, [{99}, {100}]) == 0.0


def test_k_larger_than_catalog_is_rejected():
    with pytest.raises(ValueError, match="catalog size"):
        search(example_index(), np.array([[1, 0]], dtype=np.float32), k=6)

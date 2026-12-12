import json
import os
from pathlib import Path

import faiss
import numpy as np
import pyarrow.parquet as pq
import pytest

from src.config import (
    CATALOG_FILENAME,
    EMBEDDING_DIMENSION,
    EMBEDDINGS_FILENAME,
    INDEX_FILENAME,
    MANIFEST_FILENAME,
)


def artifact_dir() -> Path:
    path = Path(os.environ.get("ARTIFACT_DIR", "artifacts"))
    if not (path / MANIFEST_FILENAME).exists():
        pytest.skip(f"Built artifacts are absent from {path}")
    return path


def test_built_artifacts_are_consistent() -> None:
    directory = artifact_dir()
    manifest = json.loads((directory / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    catalog = pq.read_table(directory / CATALOG_FILENAME)
    embeddings = np.load(directory / EMBEDDINGS_FILENAME, mmap_mode="r")
    index = faiss.read_index(str(directory / INDEX_FILENAME))

    object_ids = catalog["object_id"].to_numpy()
    expected_count = manifest["index"]["vector_count"]
    assert len(catalog) == expected_count
    assert len(np.unique(object_ids)) == expected_count
    assert embeddings.shape == (expected_count, EMBEDDING_DIMENSION)
    assert embeddings.dtype == np.float32
    assert index.ntotal == expected_count
    assert index.d == EMBEDDING_DIMENSION

    _, neighbor_ids = index.search(np.asarray(embeddings[:10]), 5)
    assert np.array_equal(neighbor_ids[:, 0], object_ids[:10])
    assert set(neighbor_ids.ravel()).issubset(set(object_ids))

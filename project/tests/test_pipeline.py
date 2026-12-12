from pathlib import Path

import faiss
import numpy as np

from src.build_index import create_index, validate_embeddings
from src.data_pipeline import deduplication_key, select_catalog


def test_catalog_selection_is_stable_and_deduplicated() -> None:
    rows = [
        {"title": "First", "description": "A  news\nitem"},
        {"title": "Duplicate", "description": "A news item"},
        {"title": "Second", "description": "Other article"},
    ]

    selected = select_catalog(rows, object_count=2)

    assert [row["object_id"] for row in selected] == [0, 1]
    assert [row["source_row"] for row in selected] == [0, 2]
    assert deduplication_key(" A\u00a0 news\nitem ") == "A news item"


def test_exact_index_persists_ids(tmp_path: Path) -> None:
    embeddings = np.eye(5, 384, dtype=np.float32)
    object_ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    validate_embeddings(embeddings, expected_count=5)
    index = create_index(embeddings, object_ids)

    index_path = tmp_path / "index.faiss"
    faiss.write_index(index, str(index_path))
    reloaded = faiss.read_index(str(index_path))
    _, ids = reloaded.search(embeddings[:1], 5)

    assert reloaded.ntotal == 5
    assert ids[0, 0] == 10

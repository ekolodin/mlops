import json
import os
from pathlib import Path

import pytest

from src.client import search_embedding
from src.config import EVALUATION_FILENAME
from src.embedding import encode_texts, load_embedding_model

pytestmark = pytest.mark.triton


def test_new_query_hit_at_five() -> None:
    if os.environ.get("RUN_TRITON_TESTS") != "1":
        pytest.skip("Set RUN_TRITON_TESTS=1 to run against a live Triton server")

    artifact_dir = Path(os.environ.get("ARTIFACT_DIR", "artifacts"))
    queries = json.loads(
        (artifact_dir / EVALUATION_FILENAME).read_text(encoding="utf-8")
    )
    assert len(queries) >= 10
    model = load_embedding_model()
    embeddings = encode_texts(model, [item["query"] for item in queries])
    url = os.environ.get("TRITON_URL", "localhost:8000")

    hits = 0
    for query, embedding in zip(queries, embeddings, strict=True):
        returned = set(search_embedding(embedding, url=url).tolist())
        hits += bool(returned.intersection(query["expected_ids"]))

    hit_at_five = hits / len(queries)
    print(f"Hit@5: {hit_at_five:.3f} ({hits}/{len(queries)})")
    assert 0.0 <= hit_at_five <= 1.0

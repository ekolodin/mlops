import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException

from src.client import MODEL_NAME, search_embedding
from src.config import CATALOG_FILENAME, EMBEDDING_DIMENSION
from src.embedding import encode_texts, load_embedding_model

pytestmark = pytest.mark.triton


def require_triton() -> str:
    if os.environ.get("RUN_TRITON_TESTS") != "1":
        pytest.skip("Set RUN_TRITON_TESTS=1 to run against a live Triton server")
    return os.environ.get("TRITON_URL", "localhost:8000")


def test_known_objects_and_recovery_after_invalid_request() -> None:
    url = require_triton()
    client = httpclient.InferenceServerClient(url=url)
    assert client.is_server_ready()
    assert client.is_model_ready(MODEL_NAME)

    invalid = httpclient.InferInput("EMBEDDING", [EMBEDDING_DIMENSION - 1], "FP32")
    invalid.set_data_from_numpy(np.zeros(EMBEDDING_DIMENSION - 1, dtype=np.float32))
    with pytest.raises(InferenceServerException):
        client.infer(MODEL_NAME, inputs=[invalid])

    artifact_dir = Path(os.environ.get("ARTIFACT_DIR", "artifacts"))
    catalog = pq.read_table(artifact_dir / CATALOG_FILENAME).slice(0, 10)
    descriptions = catalog["description"].to_pylist()
    expected_ids = catalog["object_id"].to_numpy()
    all_catalog_ids = set(
        pq.read_table(artifact_dir / CATALOG_FILENAME, columns=["object_id"])[
            "object_id"
        ].to_pylist()
    )
    model = load_embedding_model()
    embeddings = encode_texts(model, descriptions)

    for embedding, expected_id in zip(embeddings, expected_ids, strict=True):
        neighbor_ids = search_embedding(embedding, url=url, client=client)
        assert neighbor_ids[0] == expected_id
        assert len(set(neighbor_ids.tolist())) == 5
        assert set(neighbor_ids.tolist()).issubset(all_catalog_ids)

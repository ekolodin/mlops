"""Сетевой контракт модели faiss_search в Triton."""

import numpy as np
import pytest
from tritonclient.utils import InferenceServerException

from common import EMBEDDING_DIM, TOP_K, TRITON_MODEL


def test_model_metadata(search_client):
    config = search_client.client.get_model_config(TRITON_MODEL)
    assert config["backend"] == "python"
    meta = search_client.client.get_model_metadata(TRITON_MODEL)
    (inp,) = meta["inputs"]
    assert (inp["name"], inp["datatype"], inp["shape"]) == ("EMBEDDING", "FP32", [EMBEDDING_DIM])
    outputs = {out["name"]: out for out in meta["outputs"]}
    assert outputs["NEIGHBOR_IDS"]["datatype"] == "INT64"
    assert outputs["NEIGHBOR_IDS"]["shape"] == [TOP_K]


def test_repository_has_single_model(search_client):
    models = search_client.client.get_model_repository_index()
    assert [model["name"] for model in models] == [TRITON_MODEL]


def test_response_is_five_int64_ids_in_order(search_client, catalog, encoder):
    ids, scores = search_client.search(encoder.encode_one("How do I compare strings in Java?"))
    assert ids.dtype == np.int64 and ids.shape == (TOP_K,)
    assert len(set(ids.tolist())) == TOP_K
    assert all(int(item_id) in catalog for item_id in ids)
    assert np.all(np.diff(scores) <= 1e-6), "соседи должны идти по убыванию близости"


BAD_VECTORS = {
    "dim_383": np.ones(EMBEDDING_DIM - 1, dtype=np.float32),
    "dim_385": np.ones(EMBEDDING_DIM + 1, dtype=np.float32),
    "batch_2x384": np.ones((2, EMBEDDING_DIM), dtype=np.float32),
    "nan": np.full(EMBEDDING_DIM, np.nan, dtype=np.float32),
    "zero": np.zeros(EMBEDDING_DIM, dtype=np.float32),
}


@pytest.mark.parametrize("name", BAD_VECTORS)
def test_bad_vector_rejected_then_next_request_works(search_client, encoder, name):
    with pytest.raises(InferenceServerException):
        search_client.search(BAD_VECTORS[name])
    ids, _ = search_client.search(encoder.encode_one("How to exit vim?"))
    assert ids.shape == (TOP_K,)

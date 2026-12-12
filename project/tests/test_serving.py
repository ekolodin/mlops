"""Проверки сервиса и формата HTTP-ответа без запуска Triton."""

import numpy as np
import pytest

from product_search.data import sha256, write_json
from product_search.search import create_index, save_index
from product_search.serving import IndexService
from product_search.triton_client import parse_ids


@pytest.fixture
def index_folder(tmp_path):
    vectors = np.eye(5, dtype=np.float32)
    ids = np.array([20, 40, 60, 80, 100], dtype=np.int64)
    save_index(create_index(vectors, ids), tmp_path / "index.faiss")
    write_json(tmp_path / "manifest.json", {
        "dimension": 5, "count": 5,
        "index_sha256": sha256(tmp_path / "index.faiss"),
    })
    return tmp_path


def test_service_rejects_bad_input_and_handles_next_request(index_folder):
    service = IndexService(index_folder, dimension=5)
    for bad in (np.ones(4, dtype=np.float32), np.ones(5, dtype=np.float64),
                np.full(5, np.nan, dtype=np.float32), np.zeros(5, dtype=np.float32)):
        with pytest.raises(ValueError):
            service.infer(bad)
    result = service.infer(np.array([0, 0, 1, 0, 0], dtype=np.float32))
    assert result.dtype == np.int64
    assert result.shape == (5,)
    assert result[0] == 60
    assert set(result) == {20, 40, 60, 80, 100}


def test_service_verifies_index_checksum(index_folder):
    with (index_folder / "index.faiss").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        IndexService(index_folder, dimension=5)


def test_service_checks_config_dimension(index_folder):
    with pytest.raises(ValueError, match="dimensions"):
        IndexService(index_folder, dimension=384)


def test_http_response_contract():
    response = {"outputs": [{"name": "NEIGHBOR_IDS", "datatype": "INT64",
                             "shape": [5], "data": [20, 40, 60, 80, 100]}]}
    np.testing.assert_array_equal(parse_ids(response), [20, 40, 60, 80, 100])
    response["outputs"][0]["datatype"] = "FP32"
    with pytest.raises(ValueError, match="contract"):
        parse_ids(response)


def test_http_response_rejects_repeated_ids():
    response = {"outputs": [{"name": "NEIGHBOR_IDS", "datatype": "INT64",
                             "shape": [5], "data": [20, 20, 60, 80, 100]}]}
    with pytest.raises(ValueError, match="distinct"):
        parse_ids(response)

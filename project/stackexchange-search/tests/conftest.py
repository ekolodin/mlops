"""Общие фикстуры. Тесты сервиса требуют запущенного Triton (docker compose up)."""

import pytest

from client import SearchClient
from common import INDEX_META_PATH, TRITON_URL, Catalog, Encoder, read_json


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return Catalog()


@pytest.fixture(scope="session")
def index_meta() -> dict:
    return read_json(INDEX_META_PATH)


@pytest.fixture(scope="session")
def encoder() -> Encoder:
    return Encoder()


@pytest.fixture(scope="session")
def search_client() -> SearchClient:
    client = SearchClient(TRITON_URL)
    try:
        ready = client.is_ready()
    except Exception as exc:  # соединение не установлено
        pytest.fail(f"Triton недоступен по {TRITON_URL}: {exc}. Запустите docker compose up -d --wait")
    assert ready, f"Модель faiss_search не готова на {TRITON_URL}"
    return client

"""Проверка 1: известный объект находит сам себя через запущенный Triton.

Тест читает исходный заголовок из каталога, заново считает эмбеддинг той же
моделью и отправляет вектор в Triton. Первым должен вернуться ID этого заголовка.

ID выбраны заранее из разных частей диапазона. build_index.py записывает в
index_meta.json список ID с неоднозначным первым ответом (второй сосед на том же
расстоянии, т. е. совпадающий эмбеддинг); выбранные ID в него не входят.
"""

import pytest

from common import TOP_K

SELF_IDS = [0, 1, 417, 1234, 9999, 20240, 31337, 42000, 55555, 67890, 77777, 99999]


def test_self_ids_are_unambiguous(index_meta):
    assert len(SELF_IDS) >= 10
    assert not set(SELF_IDS) & set(index_meta["ambiguous_self_ids"])


@pytest.mark.parametrize("item_id", SELF_IDS)
def test_known_title_finds_itself(search_client, catalog, encoder, item_id):
    vector = encoder.encode_one(catalog[item_id])
    ids, scores = search_client.search(vector)
    assert ids.shape == (TOP_K,)
    assert all(int(found) in catalog for found in ids)
    assert int(ids[0]) == item_id, f"{item_id}: {catalog[item_id]!r} → {ids.tolist()}"
    assert scores[0] > scores[1], "первый ответ должен быть однозначным"

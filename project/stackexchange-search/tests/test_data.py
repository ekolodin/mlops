"""Каталог и запросы: размер, уникальность, воспроизводимость отбора."""

from common import (
    EXPLANATIONS_PATH,
    CATALOG_SIZE,
    MANIFEST_PATH,
    QUERIES_PATH,
    catalog_digest,
    dedup_key,
    read_json,
)


def test_catalog_has_100k_unique_items(catalog):
    frame = catalog.frame
    assert len(frame) == CATALOG_SIZE
    assert sorted(frame["id"]) == list(range(CATALOG_SIZE))
    assert frame["title"].map(dedup_key).nunique() == CATALOG_SIZE


def test_catalog_matches_manifest(catalog):
    manifest = read_json(MANIFEST_PATH)
    frame = catalog.frame.sort_values("id")
    assert catalog_digest(frame["id"], frame["title"]) == manifest["catalog"]["sha256"]


def test_queries_are_new_and_expected_ids_exist(catalog):
    queries = read_json(QUERIES_PATH)["queries"]
    assert len(queries) >= 10
    catalog_keys = {dedup_key(title) for title in catalog.titles.values()}
    for item in queries:
        assert dedup_key(item["query"]) not in catalog_keys, item["query_id"]
        assert item["expected_ids"], item["query_id"]
        assert item["primary_id"] in item["expected_ids"]
        assert all(item_id in catalog for item_id in item["expected_ids"])
        assert catalog[item["primary_id"]] == item["primary_title"]


def test_selection_is_reproducible(catalog):
    """Повторный отбор из той же ревизии датасета даёт те же объекты, ID и запросы."""
    from prepare_data import load_pairs, select

    fresh_catalog, fresh_queries, _ = select(load_pairs())
    saved = catalog.frame.sort_values("id")
    assert catalog_digest(fresh_catalog["id"], fresh_catalog["title"]) == catalog_digest(
        saved["id"], saved["title"]
    )
    assert fresh_queries == read_json(QUERIES_PATH)["queries"]


def test_every_query_has_explanation():
    """У каждого запроса есть пояснение, и оно относится к тому же тексту и тем же ID."""
    queries = read_json(QUERIES_PATH)["queries"]
    explanations = read_json(EXPLANATIONS_PATH)["explanations"]
    assert set(explanations) == {item["query_id"] for item in queries}
    for item in queries:
        note = explanations[item["query_id"]]
        assert note["query"] == item["query"]
        assert note["primary_id"] == item["primary_id"]
        assert note["primary_title"] == item["primary_title"]
        assert len(note["why"]) > 40, item["query_id"]

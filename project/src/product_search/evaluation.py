"""Локальная оценка по сохранённым эмбеддингам и HTML-отчёт."""

import json
from pathlib import Path

import faiss
import numpy as np

from product_search.data import sha256, write_json
from product_search.download import image_path
from product_search.embeddings import read_prepared
from product_search.review import image_card
from product_search.search import load_vectors, read_index, search


def hit_at_k(neighbors: np.ndarray, expected: list[set[int]]) -> float:
    if neighbors.ndim != 2 or len(neighbors) != len(expected) or not expected:
        raise ValueError("Expected one non-empty relevance set per query")
    if any(not relevant for relevant in expected):
        raise ValueError("Each query must have at least one relevant catalog image")
    return sum(bool(set(row) & relevant) for row, relevant in zip(
        neighbors, expected, strict=True
    )) / len(expected)


def evaluate_search(
    root: Path, prepared: Path, embeddings: Path, index_dir: Path, output: Path
) -> dict:
    root, prepared, embeddings, index_dir, output = map(
        Path, (root, prepared, embeddings, index_dir, output)
    )
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    model_manifest = json.loads((embeddings / "manifest.json").read_text(encoding="utf-8"))
    index_manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    if sha256(embeddings / "manifest.json") != index_manifest["embeddings_manifest_sha256"]:
        raise ValueError("Index and embeddings belong to different runs")
    if sha256(index_dir / "index.faiss") != index_manifest["index_sha256"]:
        raise ValueError("Index checksum mismatch")
    for name in ("catalog.csv", "queries.json", "manifest.json"):
        if sha256(prepared / name) != model_manifest["prepared_sha256"][name]:
            raise ValueError(f"Prepared data differs from embedding inputs: {name}")
    catalog, queries = read_prepared(prepared)
    catalog_vectors, catalog_ids = load_vectors(embeddings, "catalog", model_manifest)
    query_vectors, query_ids = load_vectors(embeddings, "query", model_manifest)
    if not np.array_equal(catalog_ids, [row["image_id"] for row in catalog]):
        raise ValueError("Catalog ID order differs from embedding rows")
    if not np.array_equal(query_ids, [row["image_id"] for row in queries]):
        raise ValueError("Query ID order differs from embedding rows")
    if set(catalog_ids) & set(query_ids):
        raise ValueError("Query IDs leaked into the catalog")
    index = read_index(index_dir / "index.faiss")
    if index.d != catalog_vectors.shape[1] or index.ntotal != len(catalog_ids):
        raise ValueError("Index dimensions differ from catalog")
    if not np.array_equal(faiss.vector_to_array(index.id_map), catalog_ids):
        raise ValueError("Index image IDs differ from catalog")
    faiss.omp_set_num_threads(4)
    scores, neighbors = search(index, query_vectors, k=5)
    by_id = {row["image_id"]: row for row in catalog}
    expected = []
    for query in queries:
        relevant = {
            row["image_id"] for row in catalog
            if int(row["product_id"]) == int(query["product_id"])
        }
        if not relevant or relevant != set(query["expected_image_ids"]):
            raise ValueError(f"Incorrect relevance labels: {query['image_id']}")
        expected.append(relevant)
    results = []
    for query, row_ids, row_scores, relevant in zip(
        queries, neighbors, scores, expected, strict=True
    ):
        if any(int(identifier) not in by_id for identifier in row_ids):
            raise ValueError("Search returned an ID outside the catalog")
        results.append({
            "query_id": query["image_id"],
            "expected_image_ids": sorted(relevant),
            "neighbor_ids": [int(value) for value in row_ids],
            "scores": [float(value) for value in row_scores],
            "hit": bool(set(row_ids) & relevant),
        })
    # A mechanical sanity check, not the final raw-image/Triton acceptance test.
    sample_count = min(10, len(catalog))
    self_scores, self_ids = search(index, catalog_vectors[:sample_count], k=5)
    self_results = [{
        "image_id": int(catalog_ids[i]),
        "top1_id": int(self_ids[i, 0]),
        "top1_matches": bool(self_ids[i, 0] == catalog_ids[i]),
        "top_two_nearly_tied": bool(abs(self_scores[i, 0] - self_scores[i, 1]) <= 1e-6),
    } for i in range(sample_count)]
    report = {
        "scope": "local FAISS, cached embeddings, prototype (not Triton acceptance)",
        "catalog_size": len(catalog),
        "query_count": len(queries),
        "hit_at_5": hit_at_k(neighbors, expected),
        "hits": sum(row["hit"] for row in results),
        "self_check_cached": self_results,
        "results": results,
        "index_manifest_sha256": sha256(index_dir / "manifest.json"),
        "embeddings_manifest_sha256": sha256(embeddings / "manifest.json"),
        "prepared_manifest_sha256": sha256(prepared / "manifest.json"),
    }
    html = render_results(root, queries, by_id, report)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "results.json", report)
    (output / "report.html").write_text(html, encoding="utf-8")
    return {
        "catalog_size": len(catalog), "query_count": len(queries),
        "hits": report["hits"], "hit_at_5": report["hit_at_5"],
        "cached_self_top1_matches": sum(row["top1_matches"] for row in self_results),
        "cached_self_count": sample_count,
    }


def render_results(root: Path, queries: list[dict], catalog: dict, report: dict) -> str:
    checked_paths = set()

    def card(row, label):
        if row["path"] not in checked_paths:
            if sha256(image_path(root, row["path"])) != row["sha256"]:
                raise ValueError(f"Report image changed: {row['path']}")
            checked_paths.add(row["path"])
        return image_card(root, row, label)

    sections = []
    for query, result in zip(queries, report["results"], strict=True):
        cards = [card(query, "Запрос")]
        for position, (identifier, score) in enumerate(zip(
            result["neighbor_ids"], result["scores"], strict=True
        ), start=1):
            correct = identifier in result["expected_image_ids"]
            label = f"#{position} · cosine {score:.4f} · " + (
                "product_id совпадает по разметке" if correct
                else "product_id не совпадает по разметке"
            )
            cards.append(card(catalog[identifier], label))
        expected_cards = "".join(
            card(catalog[identifier], "Ожидаемый ответ по разметке")
            for identifier in result["expected_image_ids"]
        )
        outcome = "НАЙДЕН" if result["hit"] else "НЕ НАЙДЕН"
        sections.append(
            f"<section><h2>Запрос {query['image_id']}: {outcome}</h2>"
            f"<div class='grid'>{''.join(cards)}</div>"
            f"<details><summary>Правильные ответы из каталога</summary>"
            f"<div class='grid'>{expected_cards}</div></details></section>"
        )
    return """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SOP — результаты поиска FAISS</title><style>
body{font:16px/1.5 system-ui;max-width:1500px;margin:32px auto;padding:0 20px;
background:#f4f6f8;color:#172638}section{background:white;padding:20px;margin:24px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}
figure{margin:0}img{width:100%;height:220px;object-fit:contain;background:#eef0f2}
figcaption{overflow-wrap:anywhere}small{color:#526171}details{margin-top:20px}
</style><h1>Поиск по прототипу: DINOv2 + FAISS</h1>
<p>Точный поиск по сохранённым векторам. Совпадение определяется по product_id SOP.
Внешне похожая модель товара может иметь другой ID. Разметка не заменяет визуальный разбор.
Cosine — мера близости, а не вероятность. Это локальная проверка, без Triton.</p>
""" + (
        f"<p><strong>Hit@5: {report['hit_at_5']:.1%} "
        f"({report['hits']} из {report['query_count']}).</strong> "
        f"Каталог: {report['catalog_size']} снимков.</p>"
    ) + "".join(sections) + "</html>"

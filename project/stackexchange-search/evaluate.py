"""Hit@5 по новым запросам: тексты из eval/queries.json отправляются в запущенный Triton.

Ожидаемые ID записаны в queries.json скриптом prepare_data.py до поиска,
пояснения к ним — в eval/explanations.json.
Считаем две метрики:

* Hit@5 — доля запросов, у которых хотя бы один ID из expected_ids попал в пятёрку;
* Hit@5 (основная цель) — то же только для primary_id, той пары, из которой взят запрос.

Результат по каждому запросу пишется в eval/results.json.
"""

from __future__ import annotations

import argparse
import sys

from client import SearchClient
from common import (
    EVAL_DIR,
    EXPLANATIONS_PATH,
    QUERIES_PATH,
    TRITON_URL,
    Catalog,
    Encoder,
    dedup_key,
    read_json,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=TRITON_URL)
    parser.add_argument("--verbose", action="store_true", help="печатать пятёрку для каждого запроса")
    args = parser.parse_args()

    queries = read_json(QUERIES_PATH)["queries"]
    explanations = read_json(EXPLANATIONS_PATH)["explanations"]
    catalog = Catalog()
    catalog_keys = {dedup_key(title) for title in catalog.titles.values()}
    client = SearchClient(args.url)
    vectors = Encoder().encode([item["query"] for item in queries])

    rows = []
    for item, vector in zip(queries, vectors, strict=True):
        if dedup_key(item["query"]) in catalog_keys:
            raise RuntimeError(f"{item['query_id']}: запрос есть в каталоге")
        ids, scores = client.search(vector)
        expected = set(item["expected_ids"])
        found = [int(i) for i in ids]
        hit_ranks = [rank for rank, i in enumerate(found, start=1) if i in expected]
        rows.append(
            {
                "query_id": item["query_id"],
                "query": item["query"],
                "primary_id": item["primary_id"],
                "expected_ids": item["expected_ids"],
                "why_expected": explanations[item["query_id"]]["why"],
                "neighbor_ids": found,
                "scores": [round(float(s), 4) for s in scores],
                "neighbor_titles": [catalog[i] for i in found],
                "hit": bool(hit_ranks),
                "first_hit_rank": hit_ranks[0] if hit_ranks else None,
                "primary_hit": item["primary_id"] in found,
            }
        )

    total = len(rows)
    hits = sum(row["hit"] for row in rows)
    primary_hits = sum(row["primary_hit"] for row in rows)
    top1 = sum(row["first_hit_rank"] == 1 for row in rows)
    summary = {
        "queries": total,
        "hit_at_5": hits / total,
        "hits": hits,
        "primary_hit_at_5": primary_hits / total,
        "primary_hits": primary_hits,
        "hit_at_1": top1 / total,
    }
    write_json(EVAL_DIR / "results.json", {"summary": summary, "results": rows})

    print("| Запрос | Hit | Ранг | Ожидаемые ID | Ответ Triton (5 ID) |")
    print("|---|:-:|:-:|---|---|")
    for row in rows:
        expected = row["expected_ids"]
        shown = ", ".join(map(str, expected[:3])) + (f" … (+{len(expected) - 3})" if len(expected) > 3 else "")
        mark = "✅" if row["hit"] else "❌"
        rank = row["first_hit_rank"] or "—"
        print(f"| {row['query_id']}: {row['query']} | {mark} | {rank} | {shown} | {row['neighbor_ids']} |")
        if args.verbose:
            for i, (nid, title) in enumerate(zip(row["neighbor_ids"], row["neighbor_titles"]), 1):
                print(f"|   {i}. {nid}: {title} | | | | |")
    print()
    print(f"Hit@5 = {hits}/{total} = {summary['hit_at_5']:.2f}")
    print(f"Hit@5 (основная цель) = {primary_hits}/{total} = {summary['primary_hit_at_5']:.2f}")
    print(f"Hit@1 = {top1}/{total} = {summary['hit_at_1']:.2f}")
    print(f"Подробности: {EVAL_DIR / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

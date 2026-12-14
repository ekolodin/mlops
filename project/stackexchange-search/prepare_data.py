"""Отбор 100 000 заголовков в каталог, присвоение ID и подготовка запросов для Hit@5.

Правило отбора (детерминированное, без случайного сида):

1. Берём подмножество ``title-title-pair`` датасета на зафиксированной ревизии.
   Каждая строка — пара заголовков вопросов, которые на Stack Exchange отмечены
   как дубликаты.
2. Каждый заголовок нормализуем (``normalize_text``: схлопываем пробелы). Ключ
   уникальности — нормализованный текст без учёта регистра (``dedup_key``): модель
   uncased и не различает такие варианты. Заголовок, который встречается в
   нескольких парах, попадает в каталог один раз. Из вариантов, отличающихся
   регистром, оставляем лексикографически первый.
3. Порядок заголовков задаёт SHA-256 ключа: он не зависит от порядка строк
   в датасете и выглядит как случайная перестановка.
4. Запросы для Hit@5: проходим пары в порядке SHA-256 от «ключ1 + ключ2» и
   берём первые 50 пар (запрос, цель) с разными ключами. Запрос в каталог не
   попадает ни в каком регистре, цель попадает обязательно. Из каждой пары
   по очереди пробуем обе ориентации. Цели и запросы не повторяются.
5. Каталог = все цели + первые по порядку SHA-256 заголовки, пока не наберётся
   100 000. ID — номер заголовка в каталоге, упорядоченном по SHA-256 от
   ``"id\x1f" + ключ`` (0…99 999).
6. Ожидаемые ID запроса — все заголовки каталога, с которыми он образует пару
   в датасете (цель из п. 4 всегда среди них).

Запуск: ``python prepare_data.py`` — записать артефакты;
``python prepare_data.py --check`` — отобрать заново и сравнить с сохранённым.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict

import pandas as pd
from datasets import load_dataset

from common import (
    CATALOG_PATH,
    CATALOG_SIZE,
    DATASET_CONFIG,
    DATASET_NAME,
    DATASET_REVISION,
    MANIFEST_PATH,
    N_QUERIES,
    QUERIES_PATH,
    catalog_digest,
    dedup_key,
    normalize_text,
    read_json,
    stable_hash,
    write_json,
)


def load_pairs() -> list[tuple[str, str]]:
    dataset = load_dataset(
        DATASET_NAME, DATASET_CONFIG, split="train", revision=DATASET_REVISION
    )
    pairs = []
    for title1, title2 in zip(dataset["title1"], dataset["title2"], strict=True):
        title1, title2 = normalize_text(title1), normalize_text(title2)
        if title1 and title2:
            pairs.append((title1, title2))
    return pairs


def select(pairs: list[tuple[str, str]]) -> tuple[pd.DataFrame, list[dict], dict]:
    # Варианты написания каждого ключа и граф дубликатов на уровне ключей.
    variants: dict[str, set[str]] = defaultdict(set)
    partners: dict[str, set[str]] = defaultdict(set)
    for title1, title2 in pairs:
        key1, key2 = dedup_key(title1), dedup_key(title2)
        variants[key1].add(title1)
        variants[key2].add(title2)
        if key1 != key2:
            partners[key1].add(key2)
            partners[key2].add(key1)
    display = {key: min(texts) for key, texts in variants.items()}
    rank = {key: stable_hash(key) for key in display}

    # Запросы для Hit@5 выбираем до каталога, чтобы исключить их из него.
    query_pairs: list[tuple[str, str]] = []
    queries: set[str] = set()
    targets: set[str] = set()
    ordered_pairs = sorted(
        {tuple(sorted((dedup_key(a), dedup_key(b)))) for a, b in pairs},
        key=lambda pair: stable_hash(pair[0] + "\x1f" + pair[1]),
    )
    for key_a, key_b in ordered_pairs:
        if len(query_pairs) == N_QUERIES:
            break
        if key_a == key_b:
            continue
        for query, target in ((key_a, key_b), (key_b, key_a)):
            used = queries | targets
            if query not in used and target not in used:
                query_pairs.append((query, target))
                queries.add(query)
                targets.add(target)
                break

    remaining = CATALOG_SIZE - len(targets)
    fill = []
    for key in sorted(display, key=rank.__getitem__):
        if len(fill) == remaining:
            break
        if key not in queries and key not in targets:
            fill.append(key)
    # ID задаёт отдельный хеш: иначе цели запросов, добавленные вне общего порядка,
    # получили бы ID в самом конце диапазона.
    chosen = sorted(targets | set(fill), key=lambda key: stable_hash("id\x1f" + key))
    if len(chosen) != CATALOG_SIZE:
        raise RuntimeError(f"Отобрано {len(chosen)} заголовков вместо {CATALOG_SIZE}")

    key_to_id = {key: item_id for item_id, key in enumerate(chosen)}
    catalog = pd.DataFrame(
        {
            "id": pd.Series(range(len(chosen)), dtype="int64"),
            "title": [display[key] for key in chosen],
        }
    )

    query_records = []
    for number, (query, target) in enumerate(query_pairs, start=1):
        expected = sorted(key_to_id[key] for key in partners[query] if key in key_to_id)
        query_records.append(
            {
                "query_id": f"q{number:02d}",
                "query": display[query],
                "primary_id": key_to_id[target],
                "primary_title": display[target],
                "expected_ids": expected,
                "reason": (
                    "В датасете Stack Exchange Duplicates запрос и каждый заголовок из "
                    "expected_ids образуют пару вопросов, закрытых как дубликаты. "
                    "Сам запрос в каталог не включён ни в каком регистре."
                ),
            }
        )

    stats = {
        "pairs_after_cleaning": len(pairs),
        "unique_titles": len(display),
        "titles_with_case_variants": sum(len(v) > 1 for v in variants.values()),
        "self_pairs_skipped": sum(dedup_key(a) == dedup_key(b) for a, b in pairs),
    }
    return catalog, query_records, stats


def build_manifest(catalog: pd.DataFrame, queries: list[dict], stats: dict) -> dict:
    return {
        "dataset": {
            "name": DATASET_NAME,
            "config": DATASET_CONFIG,
            "split": "train",
            "revision": DATASET_REVISION,
        },
        "rule": (__doc__ or "").split("Запуск:")[0].strip(),
        "stats": stats,
        "catalog": {
            "size": len(catalog),
            "unique_ids": int(catalog["id"].nunique()),
            "unique_titles": int(catalog["title"].str.casefold().nunique()),
            "sha256": catalog_digest(catalog["id"], catalog["title"]),
        },
        "queries": {"count": len(queries), "path": "eval/queries.json"},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="отобрать заново и сравнить с сохранёнными каталогом и запросами",
    )
    args = parser.parse_args()

    catalog, queries, stats = select(load_pairs())
    manifest = build_manifest(catalog, queries, stats)

    if args.check:
        saved = read_json(MANIFEST_PATH)
        saved_queries = read_json(QUERIES_PATH)["queries"]
        same_catalog = saved["catalog"]["sha256"] == manifest["catalog"]["sha256"]
        same_queries = saved_queries == queries
        print(f"каталог совпадает: {same_catalog} ({manifest['catalog']['sha256']})")
        print(f"запросы совпадают: {same_queries}")
        return 0 if same_catalog and same_queries else 1

    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(CATALOG_PATH, index=False)
    write_json(MANIFEST_PATH, manifest)
    write_json(
        QUERIES_PATH,
        {
            "note": (
                "Запросы и ожидаемые ID записаны prepare_data.py до запуска поиска. "
                "Ни один запрос не входит в каталог."
            ),
            "queries": queries,
        },
    )
    print(f"Пар после очистки: {stats['pairs_after_cleaning']}")
    print(f"Уникальных заголовков (без учёта регистра): {stats['unique_titles']}")
    print(f"Каталог: {len(catalog)} заголовков, уникальных ID: {catalog['id'].nunique()}")
    print(f"SHA-256 каталога: {manifest['catalog']['sha256']}")
    print(f"Запросов для Hit@5: {len(queries)}")
    print(f"Записано: {CATALOG_PATH}, {MANIFEST_PATH}, {QUERIES_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

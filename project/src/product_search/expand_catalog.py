"""Расширение каталога ракурсами товаров и применение выбранных запросов."""

import csv
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from product_search.data import (
    METADATA_FILES, candidate_order, inspect_image, read_metadata, sha256, write_json,
)


def expand_catalog(
    root: Path, base: Path, output: Path, catalog_size: int | None = None,
    query_selection: Path | None = None,
) -> dict:
    """Меняет размер каталога и при необходимости заменяет запросы по плану.

    Исключает копии запросов; выбранные ответы имеют приоритет при удалении дублей.
    """
    root, base, output = Path(root), Path(base), Path(output)
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    baseline = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    for name in ("catalog.csv", "queries.json"):
        if sha256(base / name) != baseline["artifacts_sha256"][name]:
            raise ValueError(f"Baseline checksum mismatch: {name}")
    for name in METADATA_FILES:
        if sha256(root / name) != baseline["metadata_sha256"][name]:
            raise ValueError(f"Different dataset metadata: {name}")
    records = read_metadata(root)
    by_id = {row.image_id: row for row in records}
    queries = json.loads((base / "queries.json").read_text(encoding="utf-8"))
    with (base / "catalog.csv").open(encoding="utf-8", newline="") as stream:
        original = list(csv.DictReader(stream))
    base_size = baseline["selection"]["catalog_size"]
    if len(original) != base_size or len(queries) != baseline["selection"]["query_count"]:
        raise ValueError("Baseline counts differ from manifest")
    size = base_size if catalog_size is None else catalog_size
    if size < 1 or size + len(queries) > len(records):
        raise ValueError("Requested catalog size must be positive and fit dataset")
    print(f"Preparing catalog: target={size}, fixed queries={len(queries)}", flush=True)
    seen, inspected, duplicates = {}, {}, {}

    def inspect(identifier):
        if identifier not in by_id:
            raise ValueError(f"Unknown image ID: {identifier}")
        if identifier not in inspected:
            inspected[identifier] = inspect_image(root, by_id[identifier])
        return inspected[identifier]

    replacement_plan = None
    approved_answers = []
    if query_selection is not None:
        replacement_plan = json.loads(Path(query_selection).read_text(encoding="utf-8-sig"))
        if replacement_plan["base_queries_sha256"] != sha256(base / "queries.json"):
            raise ValueError("Selection belongs to different base queries")
        replaced_categories = set()
        for replacement in replacement_plan["replacements"]:
            category = replacement["category_id"]
            positions = [i for i, row in enumerate(queries) if row["category_id"] == category]
            if len(positions) != 1 or category in replaced_categories:
                raise ValueError("Each replacement must target one distinct existing category")
            replaced_categories.add(category)
            query = replacement["query"]
            answers = replacement["expected_views"]
            if query["category_id"] != category or not answers:
                raise ValueError("Replacement needs matching category and expected views")
            for row in [query, *answers]:
                actual = inspect(row["image_id"])
                if any(row[key] != value for key, value in actual.items()):
                    raise ValueError(f"Selected image changed: {row['image_id']}")
                if row["product_id"] != query["product_id"]:
                    raise ValueError("Expected views must belong to the query product")
            pixels = [row["pixel_sha256"] for row in [query, *answers]]
            if len(set(pixels)) != len(pixels):
                raise ValueError("Selected query and answers must have distinct pixels")
            queries[positions[0]] = {
                **query, "expected_image_ids": sorted(row["image_id"] for row in answers),
                "relevance_reason": replacement["reason"],
            }
            approved_answers.extend(answers)

    for query in queries:
        actual = inspect(query["image_id"])
        if any(query[field] != value for field, value in actual.items()):
            raise ValueError(f"Query changed: {query['image_id']}")
        if actual["pixel_sha256"] in seen:
            raise ValueError("Baseline queries have duplicate pixels")
        seen[actual["pixel_sha256"]] = actual["image_id"]
    query_ids = {row["image_id"] for row in queries}
    products = {row["product_id"] for row in queries}
    if not queries or len(query_ids) != len(queries):
        raise ValueError("Expected non-empty, unique query IDs")
    selected, catalog = set(), []

    def add(identifier):
        if identifier in selected or identifier in query_ids:
            return
        row = inspect(identifier)
        previous = seen.get(row["pixel_sha256"])
        if previous is not None:
            duplicates[identifier] = previous
            return
        selected.add(identifier)
        catalog.append(row)
        seen[row["pixel_sha256"]] = identifier
        if len(catalog) % 1000 == 0:
            print(f"Catalog: {len(catalog)}/{size} unique images", flush=True)

    # Manual expected IDs take priority over other copies of the same pixels.
    for row in approved_answers:
        add(row["image_id"])
    # Preserve original correct representatives before adding further views.
    for row in sorted(original, key=lambda row: int(row["image_id"])):
        if int(row["product_id"]) in products:
            actual = inspect(int(row["image_id"]))
            if actual["sha256"] != row["sha256"]:
                raise ValueError(f"Baseline image changed: {row['image_id']}")
            add(actual["image_id"])
    for record in records:
        if record.product_id in products:
            add(record.image_id)
    reserved_count = len(catalog)
    if reserved_count > size:
        raise ValueError(
            f"All query-product views need {reserved_count} slots; catalog has {size}"
        )
    _, fillers = candidate_order(records, baseline["selection"]["seed"])
    for record in fillers:
        if len(catalog) == size:
            break
        add(record.image_id)
    if len(catalog) != size:
        raise ValueError("Not enough distinct images to fill catalog")
    catalog.sort(key=lambda row: row["image_id"])
    for query in queries:
        expected = [row["image_id"] for row in catalog
                    if row["product_id"] == query["product_id"]]
        if not expected or not set(query["expected_image_ids"]).issubset(expected):
            raise ValueError(f"Lost original relevant answers for {query['image_id']}")
        query["expected_image_ids"] = expected

    output.mkdir(parents=True, exist_ok=False)
    with (output / "catalog.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(catalog[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(catalog)
    write_json(output / "queries.json", queries)
    manifest = {
        **baseline,
        "preparation_version": 4,
        "pillow_version": version("Pillow"),
        "selection": {
            **baseline["selection"],
            "catalog_size": size,
            "algorithm": "fixed-query-all-views-v1; original positives first; sha256 fillers",
            "protocol_note": "Changed gallery composition; not an encoder improvement",
        },
        "base_artifacts_sha256": {
            name: sha256(base / name)
            for name in ("manifest.json", "catalog.csv", "queries.json")
        },
        "counts": {
            "metadata_images": len(records),
            "inspected_images": len(inspected),
            "catalog_images": len(catalog),
            "catalog_products": len({row["product_id"] for row in catalog}),
            "query_images": len(queries),
            "query_product_views": reserved_count,
            "catalog_categories": dict(sorted(Counter(row["category_id"] for row in catalog).items())),
            "relevant_per_query": {
                str(row["image_id"]): len(row["expected_image_ids"]) for row in queries
            },
        },
        "duplicate_candidates": [
            {"image_id": key, "same_pixels_as": value}
            for key, value in sorted(duplicates.items())
        ],
        "artifacts_sha256": {
            name: sha256(output / name) for name in ("catalog.csv", "queries.json")
        },
    }
    if replacement_plan is not None:
        manifest["query_replacement"] = {
            "selection_sha256": sha256(Path(query_selection)),
            "plan": replacement_plan,
            "note": "New manually selected queries; not comparable to the original 9/12 score",
        }
    write_json(output / "manifest.json", manifest)
    return manifest["counts"]

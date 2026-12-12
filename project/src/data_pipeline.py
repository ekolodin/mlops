import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections.abc import Iterable, Mapping
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

from src.config import (
    CATALOG_FILENAME,
    DATASET_CONFIG,
    DATASET_NAME,
    DATASET_REVISION,
    DATASET_SPLIT,
    DEFAULT_ARTIFACT_DIR,
    EVALUATION_FILENAME,
)

_WHITESPACE = re.compile(r"\s+")


def deduplication_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return _WHITESPACE.sub(" ", normalized).strip()


def select_catalog(
    rows: Iterable[Mapping[str, object]], object_count: int
) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    seen_descriptions: set[str] = set()

    for source_row, row in enumerate(rows):
        title = str(row["title"]).strip()
        description = str(row["description"]).strip()
        key = deduplication_key(description)
        if not title or not key or key in seen_descriptions:
            continue

        seen_descriptions.add(key)
        selected.append(
            {
                "object_id": len(selected),
                "source_row": source_row,
                "title": title,
                "description": description,
            }
        )
        if len(selected) == object_count:
            break

    if len(selected) != object_count:
        raise ValueError(
            f"Dataset yielded {len(selected)} unique objects, expected {object_count}"
        )
    return selected


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataset(object_count: int, output_dir: Path) -> dict[str, object]:
    started_at = time.perf_counter()
    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
    )
    rows = select_catalog(dataset, object_count)

    output_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = output_dir / CATALOG_FILENAME
    schema = pa.schema(
        [
            ("object_id", pa.int64()),
            ("source_row", pa.int64()),
            ("title", pa.string()),
            ("description", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), catalog_path)

    evaluation_queries = [
        {
            "query": row["title"],
            "expected_ids": [row["object_id"]],
            "reason": "The title and catalog description come from the same AG News row.",
        }
        for row in rows[:10]
    ]
    evaluation_path = output_dir / EVALUATION_FILENAME
    evaluation_path.write_text(
        json.dumps(evaluation_queries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "object_count": len(rows),
        "unique_id_count": len({row["object_id"] for row in rows}),
        "dataset": DATASET_NAME,
        "dataset_revision": DATASET_REVISION,
        "catalog_sha256": sha256_file(catalog_path),
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
    }
    print(json.dumps(report, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a deterministic AG News catalog.")
    parser.add_argument("--count", type=int, default=1_000)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    prepare_dataset(arguments.count, arguments.output_dir)

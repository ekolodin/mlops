"""Воспроизводимый отбор каталога и запросов SOP без участия модели."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageOps

from product_search.download import (
    REPOSITORY,
    REVISION,
    SOURCE_URL,
    download_file,
    image_path,
    prefetch,
)

METADATA_FILES = ("Ebay_train.txt", "Ebay_test.txt")
PREPARATION_VERSION = 1


@dataclass(frozen=True)
class Record:
    image_id: int
    product_id: int
    category_id: int
    path: str
    original_split: str


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_metadata(root: Path) -> list[Record]:
    """Читает train и test, сохраняя ID и проверяя связи между ними."""
    records = []
    ids, paths = set(), set()
    products = {}
    for filename in METADATA_FILES:
        split = "train" if filename == "Ebay_train.txt" else "test"
        with (root / filename).open(encoding="utf-8-sig") as stream:
            if stream.readline().split() != [
                "image_id", "class_id", "super_class_id", "path"
            ]:
                raise ValueError(f"Unexpected metadata header: {filename}")
            for line_number, line in enumerate(stream, start=2):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 4:
                    raise ValueError(f"Invalid row: {filename}:{line_number}")
                image_id, product_id, category_id = map(int, parts[:3])
                if min(image_id, product_id, category_id) < 1:
                    raise ValueError("SOP IDs must be positive integers")
                path = parts[3]
                image_path(root, path)
                if image_id in ids or path in paths:
                    raise ValueError(f"Repeated image ID or path: {image_id}, {path}")
                mapping = (category_id, split)
                if product_id in products and products[product_id] != mapping:
                    raise ValueError(f"Inconsistent product mapping: {product_id}")
                products[product_id] = mapping
                ids.add(image_id)
                paths.add(path)
                records.append(Record(image_id, product_id, category_id, path, split))
    if not records:
        raise ValueError("Metadata contains no images")
    return sorted(records, key=lambda record: record.image_id)


def rank(seed: int, kind: str, identifier: int) -> str:
    return hashlib.sha256(f"{seed}:{kind}:{identifier}".encode()).hexdigest()


def candidate_order(records: list[Record], seed: int):
    """Распределяет запросы по категориям и упорядочивает кандидатов каталога."""
    groups = defaultdict(list)
    for record in records:
        groups[record.product_id].append(record)
    categories = defaultdict(list)
    for product_id, images in groups.items():
        if len(images) >= 2:
            categories[images[0].category_id].append(product_id)
    for product_ids in categories.values():
        product_ids.sort(key=lambda pid: rank(seed, "product", pid))
    products = []
    for offset in range(max(map(len, categories.values()), default=0)):
        for category in sorted(categories):
            if offset < len(categories[category]):
                products.append(categories[category][offset])
    query_groups = [
        sorted(groups[pid], key=lambda row: rank(seed, "query", row.image_id))
        for pid in products
    ]
    fillers = sorted(records, key=lambda row: rank(seed, "catalog", row.image_id))
    return query_groups, fillers


def inspect_image(root: Path, record: Record) -> dict:
    """Вычисляет хеши файла и RGB-пикселей с учётом EXIF и размеров."""
    path = image_path(root, record.path)
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        rgb.load()  # Reject corrupt/truncated images instead of silently skipping them.
        pixel_hash = hashlib.sha256(f"RGB:{rgb.width}:{rgb.height}:".encode())
        pixel_hash.update(rgb.tobytes())
        return {
            **asdict(record),
            "sha256": sha256(path),
            "pixel_sha256": pixel_hash.hexdigest(),
            "width": rgb.width,
            "height": rgb.height,
        }


def prepare(
    root: Path,
    output: Path,
    catalog_size: int = 1000,
    query_count: int = 12,
    seed: int = 2026,
    download: bool = False,
) -> dict:
    """Создаёт каталог и запросы без перезаписи существующих результатов.

    Исключает точные пиксельные дубли и записывает ответы по ID товара.
    """
    root, output = Path(root), Path(output)
    if catalog_size < 1 or not 1 <= query_count <= catalog_size:
        raise ValueError("Require catalog_size >= query_count >= 1")
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new directory: {output}")
    if download:
        prefetch(root, list(METADATA_FILES))
    records = read_metadata(root)
    if catalog_size + query_count > len(records):
        raise ValueError("Not enough metadata rows for requested catalog and queries")
    query_groups, fillers = candidate_order(records, seed)
    if download:
        # A small buffer reduces serial downloads after duplicate removal.
        candidates = [r.path for group in query_groups[:query_count] for r in group[:2]]
        candidates += [r.path for r in fillers[:catalog_size + 32]]
        prefetch(root, candidates)

    inspected, duplicates, seen = {}, {}, {}

    def inspect(record):
        if record.image_id not in inspected:
            if download:
                download_file(root, record.path)
            inspected[record.image_id] = inspect_image(root, record)
        return inspected[record.image_id]

    def duplicate(row):
        previous = seen.get(row["pixel_sha256"])
        if previous is None:
            return False
        duplicates[row["image_id"]] = previous
        return True

    catalog, queries = [], []
    for group in query_groups:
        pair = []
        for record in group:
            row = inspect(record)
            if duplicate(row):
                continue
            if pair and pair[0]["pixel_sha256"] == row["pixel_sha256"]:
                duplicates[row["image_id"]] = pair[0]["image_id"]
                continue
            pair.append(row)
            if len(pair) == 2:
                break
        if len(pair) < 2:
            continue
        query, anchor = pair
        queries.append(query)
        catalog.append(anchor)
        for row in pair:
            seen[row["pixel_sha256"]] = row["image_id"]
        if len(queries) == query_count:
            break
    if len(queries) != query_count:
        raise ValueError("Not enough products with two distinct images for queries")
    selected_ids = {r["image_id"] for r in catalog + queries}
    for record in fillers:
        if len(catalog) == catalog_size:
            break
        if record.image_id in selected_ids:
            continue
        row = inspect(record)
        if duplicate(row):
            continue
        catalog.append(row)
        seen[row["pixel_sha256"]] = row["image_id"]
    if len(catalog) != catalog_size:
        raise ValueError("Not enough distinct images after duplicate removal")
    catalog.sort(key=lambda row: row["image_id"])
    queries.sort(key=lambda row: row["image_id"])
    for query in queries:
        query["expected_image_ids"] = [
            row["image_id"] for row in catalog
            if row["product_id"] == query["product_id"]
        ]
        query["relevance_reason"] = "Same SOP product_id; different decoded image"

    output.mkdir(parents=True, exist_ok=False)
    catalog_path, queries_path = output / "catalog.csv", output / "queries.json"
    with catalog_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(catalog[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(catalog)
    write_json(queries_path, queries)
    manifest = {
        "schema_version": 1,
        "preparation_version": PREPARATION_VERSION,
        "dataset": "Stanford Online Products",
        "official_source": "https://cvgl.stanford.edu/projects/lifted_struct/",
        "source": {
            "kind": "pinned_huggingface_mirror" if download else "local_files",
            "url": SOURCE_URL if download else None,
            "repository": REPOSITORY if download else None,
            "revision": REVISION if download else None,
        },
        "metadata_sha256": {name: sha256(root / name) for name in METADATA_FILES},
        "selection": {
            "seed": seed,
            "algorithm": "sha256-ranking-v1; category-round-robin query products",
            "catalog_size": catalog_size,
            "query_count": query_count,
            "original_splits": "train + test; no model training; not official SOP benchmark",
            "deduplication": "EXIF-transposed RGB pixels + dimensions; exact matches only",
            "inspection_scope": "selection candidates, not a full dataset audit",
        },
        "counts": {
            "metadata_images": len(records),
            "inspected_images": len(inspected),
            "catalog_images": len(catalog),
            "catalog_products": len({r["product_id"] for r in catalog}),
            "query_images": len(queries),
            "catalog_categories": dict(sorted(Counter(r["category_id"] for r in catalog).items())),
        },
        "duplicate_candidates": [
            {"image_id": key, "same_pixels_as": value}
            for key, value in sorted(duplicates.items())
        ],
        "artifacts_sha256": {
            "catalog.csv": sha256(catalog_path),
            "queries.json": sha256(queries_path),
        },
        "pillow_version": version("Pillow"),
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

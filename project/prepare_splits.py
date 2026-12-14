"""Build reproducible Stanford Online Products catalogs and held-out queries."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple


class Photo(NamedTuple):
    image_id: int
    product_id: int
    category_id: int
    path: str
    rgb_sha256: str


def read_photos(path: Path) -> list[Photo]:
    with path.open(encoding="utf-8", newline="") as manifest:
        reader = csv.DictReader(manifest)
        if reader.fieldnames != list(Photo._fields):
            raise ValueError(f"{path}: unexpected catalog columns")
        photos = [
            Photo(
                int(row["image_id"]),
                int(row["product_id"]),
                int(row["category_id"]),
                row["path"],
                row["rgb_sha256"],
            )
            for row in reader
        ]

    if len({photo.image_id for photo in photos}) != len(photos):
        raise ValueError(f"{path}: repeated image_id")
    if len({photo.rgb_sha256 for photo in photos}) != len(photos):
        raise ValueError(f"{path}: repeated RGB pixel hash")
    return photos


def selection_order(photo: Photo) -> tuple[bytes, int]:
    key = f"sop-split-v1:{photo.image_id}".encode("ascii")
    return hashlib.sha256(key).digest(), photo.image_id


def reserve_queries(
    ranked_photos: list[Photo],
) -> tuple[list[tuple[Photo, Photo]], list[tuple[Photo, Photo]]]:
    by_product = defaultdict(list)
    for photo in ranked_photos:
        by_product[photo.product_id].append(photo)

    by_category = defaultdict(list)
    for views in by_product.values():
        if len(views) >= 2:
            query, reference = views[:2]
            by_category[query.category_id].append((query, reference))

    full_queries = []
    prototype_queries = []
    for category_id in sorted({photo.category_id for photo in ranked_photos}):
        pairs = by_category[category_id]
        if len(pairs) < 2:
            raise ValueError(f"Category {category_id} needs two products with multiple unique views")
        full_queries.append(pairs[0])
        prototype_queries.append(pairs[1])

    return prototype_queries, full_queries


def fill_catalog(ranked_photos: list[Photo], required: list[Photo], size: int) -> list[Photo]:
    required_ids = {photo.image_id for photo in required}
    remaining = size - len(required)
    if remaining < 0:
        raise ValueError(f"The {size}-image catalog cannot fit all required reference photos")

    extras = [photo for photo in ranked_photos if photo.image_id not in required_ids]
    if len(extras) < remaining:
        raise ValueError(f"Too few eligible photos for the {size}-image catalog")
    return sorted(required + extras[:remaining])


def write_split(directory: Path, catalog: list[Photo], pairs: list[tuple[Photo, Photo]]) -> None:
    directory.mkdir()
    expected_by_product = defaultdict(list)
    for photo in catalog:
        expected_by_product[photo.product_id].append(photo.image_id)

    with (directory / "catalog.csv").open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.writer(manifest, lineterminator="\n")
        writer.writerow(Photo._fields)
        writer.writerows(catalog)

    queries = [
        {
            **query._asdict(),
            "expected_ids": expected_by_product[query.product_id],
            "reason": f"Other photographs of the same product (SOP product_id {query.product_id}).",
        }
        for query, _ in pairs
    ]
    (directory / "queries.json").write_text(json.dumps(queries, indent=2) + "\n", encoding="utf-8")


def prepare_splits(source: Path, output: Path) -> tuple[int, int]:
    ranked_photos = sorted(read_photos(source), key=selection_order)
    prototype_queries, full_queries = reserve_queries(ranked_photos)
    held_out_ids = {query.image_id for query, _ in prototype_queries + full_queries}
    full_query_products = {query.product_id for query, _ in full_queries}
    available = [photo for photo in ranked_photos if photo.image_id not in held_out_ids]

    prototype = fill_catalog(
        [photo for photo in available if photo.product_id not in full_query_products],
        [reference for _, reference in prototype_queries],
        size=1_000,
    )
    full = fill_catalog(
        available,
        prototype + [reference for _, reference in full_queries],
        size=100_000,
    )

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging_path:
        staging = Path(staging_path)
        write_split(staging / "prototype", prototype, prototype_queries)
        write_split(staging / "full", full, full_queries)
        for split in ("prototype", "full"):
            destination = output / split
            destination.mkdir(exist_ok=True)
            for filename in ("catalog.csv", "queries.json"):
                (staging / split / filename).replace(destination / filename)

    return len(prototype_queries), len(full_queries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="Deduplicated source CSV")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for both splits")
    args = parser.parse_args()

    try:
        prototype_count, full_count = prepare_splits(args.catalog, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(f"Prototype: 1,000 catalog photos, {prototype_count} queries")
    print(f"Full: 100,000 catalog photos, {full_count} queries")
    print(f"Splits: {args.output_dir}")


if __name__ == "__main__":
    main()

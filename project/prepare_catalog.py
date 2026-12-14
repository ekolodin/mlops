"""Validate Stanford Online Products images and list unique photographs."""

import argparse
import csv
import hashlib
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image


def read_metadata(path: Path) -> list[tuple[int, int, int, str]]:
    rows = []
    image_ids = set()
    with path.open(encoding="utf-8") as source:
        if source.readline().split() != ["image_id", "class_id", "super_class_id", "path"]:
            raise ValueError(f"{path}: unexpected column names")

        for line_number, line in enumerate(source, start=2):
            try:
                *ids, relative_path = line.split(maxsplit=3)
                image_id, product_id, category_id = map(int, ids)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid metadata row") from exc

            relative_path = relative_path.strip()
            image_path = Path(relative_path)
            if not relative_path or image_path.is_absolute() or ".." in image_path.parts:
                raise ValueError(f"{path}:{line_number}: invalid image path {relative_path!r}")
            if image_id in image_ids:
                raise ValueError(f"{path}:{line_number}: repeated image_id {image_id}")
            image_ids.add(image_id)
            rows.append((image_id, product_id, category_id, relative_path))

    if not rows:
        raise ValueError(f"{path}: no image records")
    return sorted(rows)


def rgb_sha256(path: Path) -> str:
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            digest = hashlib.sha256(struct.pack(">II", *rgb.size))
            digest.update(rgb.tobytes())
            return digest.hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot decode image {path}: {exc}") from exc


def prepare_catalog(dataset_dir: Path, output: Path) -> tuple[int, int]:
    rows = read_metadata(dataset_dir / "Ebay_info.txt")
    seen_hashes = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary as manifest:
            writer = csv.writer(manifest, lineterminator="\n")
            writer.writerow(("image_id", "product_id", "category_id", "path", "rgb_sha256"))
            for image_id, product_id, category_id, relative_path in rows:
                pixel_hash = rgb_sha256(dataset_dir / relative_path)
                if pixel_hash in seen_hashes:
                    continue
                seen_hashes.add(pixel_hash)
                writer.writerow((image_id, product_id, category_id, relative_path, pixel_hash))

        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)

    return len(rows), len(seen_hashes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path, required=True, help="Directory with Ebay_info.txt"
    )
    parser.add_argument("--output", type=Path, required=True, help="Output CSV catalog")
    args = parser.parse_args()

    try:
        source_count, unique_count = prepare_catalog(args.dataset_dir, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(f"Decoded: {source_count:,}")
    print(f"Exact duplicates removed: {source_count - unique_count:,}")
    print(f"Unique photographs: {unique_count:,}")
    print(f"Catalog: {args.output}")


if __name__ == "__main__":
    main()

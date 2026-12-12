"""Расчёт и сохранение эмбеддингов каталога и запросов вместе с ID."""

import csv
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from product_search.data import sha256, write_json
from product_search.download import image_path
from product_search.encoder import ImageEncoder, load_rgb


def read_prepared(prepared: Path) -> tuple[list[dict], list[dict]]:
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    for name in ("catalog.csv", "queries.json"):
        if sha256(prepared / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"Prepared artifact checksum mismatch: {name}")
    with (prepared / "catalog.csv").open(encoding="utf-8", newline="") as stream:
        catalog = list(csv.DictReader(stream))
    queries = json.loads((prepared / "queries.json").read_text(encoding="utf-8"))
    ids = set()
    for rows, count_key in ((catalog, "catalog_size"), (queries, "query_count")):
        if not rows or len(rows) != manifest["selection"][count_key]:
            raise ValueError(f"Unexpected number of rows: {count_key}")
        for row in rows:
            row["image_id"] = int(row["image_id"])
            if row["image_id"] in ids or row["image_id"] <= 0:
                raise ValueError("Image IDs must be positive and unique across both sets")
            ids.add(row["image_id"])
    return catalog, queries


def encode_rows(
    root: Path,
    rows: list[dict],
    encoder: ImageEncoder,
    output: Path,
    name: str,
    batch_size: int,
) -> dict:
    """Записывает векторы партиями в .npy, экономя оперативную память."""
    if not rows or batch_size < 1:
        raise ValueError("Rows must not be empty and batch_size must be positive")
    ids = np.array([row["image_id"] for row in rows], dtype=np.int64)
    vector_path = output / f"{name}_embeddings.npy"
    id_path = output / f"{name}_ids.npy"
    if vector_path.exists() or id_path.exists():
        raise FileExistsError(f"Embedding files already exist for {name}")
    vectors = np.lib.format.open_memmap(
        vector_path, mode="w+", dtype=np.float32,
        shape=(len(rows), encoder.dimension),
    )
    started = perf_counter()
    try:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            images = []
            try:
                for row in batch:
                    images.append(load_rgb(image_path(root, row["path"]), row["sha256"]))
                encoded = encoder.encode_images(images)
            finally:
                for image in images:
                    image.close()
            if encoded.shape != (len(batch), encoder.dimension):
                raise ValueError("Encoder returned an unexpected batch shape")
            if not np.isfinite(encoded).all() or not np.allclose(
                np.linalg.norm(encoded, axis=1), 1.0, atol=1e-5, rtol=0
            ):
                raise ValueError("Encoder must return finite unit vectors")
            vectors[start:start + len(batch)] = encoded
            print(f"{name}: {start + len(batch)}/{len(rows)} images", flush=True)
        vectors.flush()
    finally:
        # Release the mapping even on failure (important for Windows).
        del vectors
    np.save(id_path, ids, allow_pickle=False)
    elapsed = perf_counter() - started
    return {
        "count": len(rows),
        "dimension": encoder.dimension,
        "unique_ids": int(np.unique(ids).size),
        "seconds": round(elapsed, 3),
        "images_per_second": round(len(rows) / elapsed, 3),
        "files_sha256": {
            vector_path.name: sha256(vector_path),
            id_path.name: sha256(id_path),
        },
        "files_bytes": {
            vector_path.name: vector_path.stat().st_size,
            id_path.name: id_path.stat().st_size,
        },
    }


def build_embeddings(
    root: Path,
    prepared: Path,
    output: Path,
    batch_size: int = 16,
    threads: int = 4,
    cache_dir: Path = Path(".cache/huggingface"),
    device: str = "cpu",
) -> dict:
    import torch

    root, prepared, output = Path(root), Path(prepared), Path(output)
    if output.exists():
        raise FileExistsError(f"Output exists; choose a new directory: {output}")
    if batch_size < 1 or threads < 1:
        raise ValueError("batch_size and threads must be positive")
    catalog, queries = read_prepared(prepared)
    # Check paths before downloading the model.
    for row in catalog + queries:
        if not image_path(root, row["path"]).is_file():
            raise FileNotFoundError(f"Missing image: {row['path']}")
    torch.set_num_threads(threads)
    print(f"Loading pinned DINOv2-small model ({device})...", flush=True)
    started = perf_counter()
    encoder = ImageEncoder.from_pretrained(cache_dir, device=device)
    load_seconds = perf_counter() - started
    print(f"Model ready: {encoder.dimension} dimensions", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "encoder": encoder.description(),
        "prepared_sha256": {
            name: sha256(prepared / name)
            for name in ("manifest.json", "catalog.csv", "queries.json")
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: version(name) for name in (
                    "torch", "transformers", "numpy", "Pillow", "huggingface-hub"
                )
            },
        },
        "batch_size": batch_size,
        "cpu_threads": threads,
        "compute": {
            "device": device,
            "cuda_runtime": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "tf32": False if device == "cuda" else None,
        },
        "command": sys.argv,
        "model_load_seconds": round(load_seconds, 3),
    }
    # Only a completed run gets manifest.json; partial arrays must not be used.
    for name, rows in (("catalog", catalog), ("query", queries)):
        report[name] = encode_rows(root, rows, encoder, output, name, batch_size)
    report["total_seconds"] = round(perf_counter() - started, 3)
    write_json(output / "manifest.json", report)
    return {
        "catalog_shape": [len(catalog), encoder.dimension],
        "query_shape": [len(queries), encoder.dimension],
        "dtype": "float32",
        "total_seconds": report["total_seconds"],
    }

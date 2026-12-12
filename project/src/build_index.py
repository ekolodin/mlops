import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pyarrow.parquet as pq

from src.config import (
    CATALOG_FILENAME,
    DATASET_NAME,
    DATASET_REVISION,
    DEFAULT_ARTIFACT_DIR,
    EMBEDDING_DIMENSION,
    EMBEDDINGS_FILENAME,
    INDEX_FILENAME,
    MANIFEST_FILENAME,
    MAX_SEQUENCE_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
    NEIGHBOR_COUNT,
)
from src.data_pipeline import sha256_file
from src.embedding import count_truncated_texts, encode_texts, load_embedding_model


def validate_embeddings(embeddings: np.ndarray, expected_count: int) -> None:
    expected_shape = (expected_count, EMBEDDING_DIMENSION)
    if embeddings.shape != expected_shape:
        raise ValueError(f"Expected embedding shape {expected_shape}, got {embeddings.shape}")
    if embeddings.dtype != np.float32:
        raise ValueError(f"Expected float32 embeddings, got {embeddings.dtype}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings are not L2-normalized")


def create_index(embeddings: np.ndarray, object_ids: np.ndarray) -> faiss.Index:
    if len(np.unique(object_ids)) != len(object_ids):
        raise ValueError("Object IDs must be unique")
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(EMBEDDING_DIMENSION))
    index.add_with_ids(embeddings, object_ids)
    return index


def build_index(artifact_dir: Path, batch_size: int) -> dict[str, object]:
    started_at = time.perf_counter()
    catalog_path = artifact_dir / CATALOG_FILENAME
    if not catalog_path.exists():
        raise FileNotFoundError(f"Catalog does not exist: {catalog_path}")

    catalog = pq.read_table(catalog_path)
    descriptions = catalog["description"].to_pylist()
    object_ids = catalog["object_id"].to_numpy().astype(np.int64, copy=False)

    model = load_embedding_model()
    truncated_text_count = count_truncated_texts(model, descriptions)
    embeddings = encode_texts(
        model,
        descriptions,
        batch_size=batch_size,
        show_progress_bar=True,
    )
    validate_embeddings(embeddings, len(descriptions))

    embeddings_path = artifact_dir / EMBEDDINGS_FILENAME
    np.save(embeddings_path, embeddings, allow_pickle=False)

    index = create_index(embeddings, object_ids)
    if index.ntotal != len(descriptions):
        raise ValueError(f"Index contains {index.ntotal} vectors, expected {len(descriptions)}")
    index_path = artifact_dir / INDEX_FILENAME
    faiss.write_index(index, str(index_path))

    _, nearest_ids = index.search(embeddings[:1], NEIGHBOR_COUNT)
    if nearest_ids[0, 0] != object_ids[0]:
        raise ValueError("Known-vector validation failed before saving the index")

    elapsed = time.perf_counter() - started_at
    manifest = {
        "dataset": {
            "name": DATASET_NAME,
            "revision": DATASET_REVISION,
            "selection": (
                "First N non-empty descriptions unique after Unicode NFKC, trim, "
                "and whitespace collapse; source order preserved."
            ),
        },
        "model": {
            "name": MODEL_NAME,
            "revision": MODEL_REVISION,
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
        },
        "index": {
            "type": "IndexIDMap2(IndexFlatIP)",
            "metric": "cosine via L2 normalization and inner product",
            "dimension": EMBEDDING_DIMENSION,
            "vector_count": int(index.ntotal),
            "neighbor_count": NEIGHBOR_COUNT,
        },
        "artifacts": {
            CATALOG_FILENAME: {
                "sha256": sha256_file(catalog_path),
                "bytes": catalog_path.stat().st_size,
            },
            EMBEDDINGS_FILENAME: {
                "sha256": sha256_file(embeddings_path),
                "bytes": embeddings_path.stat().st_size,
            },
            INDEX_FILENAME: {
                "sha256": sha256_file(index_path),
                "bytes": index_path.stat().st_size,
            },
        },
        "build": {
            "batch_size": batch_size,
            "truncated_text_count": truncated_text_count,
            "elapsed_seconds": round(elapsed, 3),
        },
    }
    manifest_path = artifact_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an exact FAISS index.")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    build_index(arguments.artifact_dir, arguments.batch_size)

"""Точный косинусный поиск с исходными ID фотографий SOP."""

import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from product_search.data import sha256, write_json


def validate_vectors(vectors: np.ndarray, dimension: int | None = None) -> None:
    if vectors.dtype != np.float32 or vectors.ndim != 2 or 0 in vectors.shape:
        raise ValueError("Expected a non-empty float32 matrix [N, D]")
    if dimension is not None and vectors.shape[1] != dimension:
        raise ValueError(f"Expected dimension {dimension}, got {vectors.shape[1]}")
    # Bound temporary memory when validating a full catalog.
    for start in range(0, len(vectors), 4096):
        batch = vectors[start:start + 4096]
        if not np.isfinite(batch).all():
            raise ValueError("Vectors contain NaN or infinity")
        if not np.allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-5, rtol=0):
            raise ValueError("Vectors must have unit L2 norm for cosine search")


def load_vectors(folder: Path, name: str, manifest: dict):
    """Загружает эмбеддинги и ID, проверяя хеши, размерность и нормализацию."""
    for filename in (f"{name}_embeddings.npy", f"{name}_ids.npy"):
        if sha256(folder / filename) != manifest[name]["files_sha256"][filename]:
            raise ValueError(f"Embedding checksum mismatch: {filename}")
    vectors = np.load(folder / f"{name}_embeddings.npy", mmap_mode="r", allow_pickle=False)
    ids = np.load(folder / f"{name}_ids.npy", allow_pickle=False)
    validate_vectors(vectors, manifest["encoder"]["dimension"])
    if vectors.shape != (manifest[name]["count"], manifest[name]["dimension"]):
        raise ValueError(f"Unexpected embedding shape for {name}")
    validate_ids(ids, len(vectors))
    return vectors, ids


def validate_ids(ids: np.ndarray, count: int) -> None:
    if ids.dtype != np.int64 or ids.shape != (count,):
        raise ValueError("Expected one int64 image ID per vector")
    if (ids <= 0).any() or len(np.unique(ids)) != count:
        raise ValueError("Image IDs must be positive and unique")


def create_index(vectors: np.ndarray, ids: np.ndarray):
    validate_vectors(vectors)
    validate_ids(ids, len(vectors))
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
    for start in range(0, len(vectors), 4096):
        index.add_with_ids(
            np.ascontiguousarray(vectors[start:start + 4096]),
            np.ascontiguousarray(ids[start:start + 4096]),
        )
    return index


def save_index(index, path: Path) -> None:
    # Python handles Unicode paths, including the Cyrillic workspace path.
    with Path(path).open("xb") as stream:
        stream.write(faiss.serialize_index(index).tobytes())


def read_index(path: Path):
    return faiss.deserialize_index(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8).copy())


def search(index, queries: np.ndarray, k: int = 5):
    validate_vectors(queries, index.d)
    if not 1 <= k <= index.ntotal:
        raise ValueError("k must be between 1 and the catalog size")
    scores, ids = index.search(np.ascontiguousarray(queries), k)
    return scores, ids


def build_index(embeddings: Path, output: Path) -> dict:
    embeddings, output = Path(embeddings), Path(output)
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    manifest = json.loads((embeddings / "manifest.json").read_text(encoding="utf-8"))
    vectors, ids = load_vectors(embeddings, "catalog", manifest)
    faiss.omp_set_num_threads(4)
    started = perf_counter()
    index = create_index(vectors, ids)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "index.faiss"
    save_index(index, path)
    # Reload before handing the artifact to the evaluation/server stages.
    restored = read_index(path)
    if restored.ntotal != len(ids) or restored.d != vectors.shape[1]:
        raise ValueError("Saved index dimensions do not match the catalog")
    if not np.array_equal(faiss.vector_to_array(restored.id_map), ids):
        raise ValueError("Saved index lost the image-ID mapping")
    report = {
        "schema_version": 1,
        "index_type": "IndexIDMap2(IndexFlatIP)",
        "metric": "cosine via inner product of L2-normalized vectors",
        "count": int(index.ntotal),
        "dimension": int(index.d),
        "unique_ids": int(np.unique(ids).size),
        "encoder": manifest["encoder"],
        "embeddings_manifest_sha256": sha256(embeddings / "manifest.json"),
        "prepared_sha256": manifest["prepared_sha256"],
        "index_sha256": sha256(path),
        "index_bytes": path.stat().st_size,
        "build_and_reload_seconds": round(perf_counter() - started, 4),
        "faiss_version": version("faiss-cpu"),
    }
    write_json(output / "manifest.json", report)
    return report

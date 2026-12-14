"""Эмбеддинги каталога и индекс FAISS.

Мера близости — косинусная: векторы каталога и запроса нормированы к единичной
длине, поэтому скалярное произведение (IndexFlatIP) равно косинусу. Поиск точный,
полным перебором. Индекс обёрнут в IndexIDMap2, поэтому FAISS возвращает ID
каталога, а не номер строки.

Пример: ``python build_index.py`` — полный каталог в artifacts/;
``python build_index.py --limit 1000 --out-dir artifacts-proto`` — прототип.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from common import (
    ARTIFACTS,
    CATALOG_PATH,
    EMBEDDING_DIM,
    MODEL_NAME,
    MODEL_REVISION,
    Encoder,
    catalog_digest,
    sha256_file,
    write_json,
)

TIE_EPS = 1e-6


def find_ambiguous(index: faiss.Index, vectors: np.ndarray, ids: np.ndarray) -> list[int]:
    """ID, для которых поиск самого себя неоднозначен.

    Это объекты, у которых второй сосед почти на том же расстоянии, что и первый,
    либо первым находится не сам объект. Такие ID не берём в тест «поиск самого себя».
    """
    scores, neighbors = index.search(vectors, 2)
    tie = (scores[:, 0] - scores[:, 1]) < TIE_EPS
    wrong = neighbors[:, 0] != ids
    return sorted(int(item_id) for item_id in ids[tie | wrong])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="взять первые N ID (прототип)")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--batch-size", type=int, default=4096, help="объектов в партии")
    parser.add_argument("--threads", type=int, default=None, help="потоков torch")
    args = parser.parse_args()

    if args.threads:
        import torch

        torch.set_num_threads(args.threads)

    catalog = pd.read_parquet(CATALOG_PATH).sort_values("id", ignore_index=True)
    if args.limit:
        catalog = catalog.head(args.limit).reset_index(drop=True)
    ids = catalog["id"].to_numpy(dtype=np.int64)
    titles = catalog["title"].tolist()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.faiss"
    if out_dir.resolve() != CATALOG_PATH.parent.resolve():
        catalog.to_parquet(out_dir / "catalog.parquet", index=False)

    encoder = Encoder()
    started = time.perf_counter()
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(EMBEDDING_DIM))
    vectors = np.empty((len(titles), EMBEDDING_DIM), dtype=np.float32)
    for start in range(0, len(titles), args.batch_size):
        stop = min(start + args.batch_size, len(titles))
        batch = encoder.encode(titles[start:stop])
        index.add_with_ids(batch, ids[start:stop])
        vectors[start:stop] = batch
        print(f"  закодировано {stop}/{len(titles)}", flush=True)
    encode_seconds = time.perf_counter() - started

    faiss.write_index(index, str(index_path))
    build_seconds = time.perf_counter() - started

    ambiguous = find_ambiguous(index, vectors, ids)
    stored_ids = faiss.vector_to_array(index.id_map)
    norms = np.linalg.norm(vectors, axis=1)

    meta = {
        "model": {
            "name": MODEL_NAME,
            "revision": MODEL_REVISION,
            "preprocessing": (
                "normalize_text (схлопнуть пробелы) → токенизатор модели "
                "(lowercase, WordPiece, обрезка до 256 токенов) → mean pooling → "
                "L2-нормализация"
            ),
            "dimension": EMBEDDING_DIM,
        },
        "index": {
            "type": "IndexIDMap2(IndexFlatIP)",
            "metric": "cosine (inner product of unit vectors)",
            "path": index_path.name,
            "ntotal": int(index.ntotal),
            "dimension": int(index.d),
            "unique_ids": int(np.unique(stored_ids).size),
            "size_bytes": index_path.stat().st_size,
            "sha256": sha256_file(index_path),
        },
        "catalog_sha256": catalog_digest(ids, titles),
        "vector_norms": {"min": float(norms.min()), "max": float(norms.max())},
        "ambiguous_self_ids": ambiguous,
        "timing_seconds": {
            "encode_and_add": round(encode_seconds, 1),
            "total_with_write": round(build_seconds, 1),
        },
    }
    write_json(out_dir / "index_meta.json", meta)

    print(f"Векторов в индексе: {index.ntotal}")
    print(f"Размерность: {index.d}")
    print(f"Уникальных ID: {meta['index']['unique_ids']}")
    print(f"Размер индекса: {meta['index']['size_bytes'] / 2**20:.1f} МиБ")
    print(f"SHA-256 индекса: {meta['index']['sha256']}")
    print(f"Время кодирования и добавления: {encode_seconds:.1f} с")
    print(f"Неоднозначных для поиска самого себя ID: {len(ambiguous)}")
    print(f"Записано: {index_path}, {out_dir / 'index_meta.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

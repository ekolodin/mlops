"""Общие настройки и функции: данные, модель, предобработка, чтение каталога."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
# Каталог с индексом и таблицей ID → текст; относительный путь считается от папки проекта.
ARTIFACTS = ROOT / os.environ.get("ARTIFACTS_DIR", "artifacts")
EVAL_DIR = ROOT / "eval"

CATALOG_PATH = ARTIFACTS / "catalog.parquet"
MANIFEST_PATH = ARTIFACTS / "manifest.json"
INDEX_PATH = ARTIFACTS / "index.faiss"
INDEX_META_PATH = ARTIFACTS / "index_meta.json"
QUERIES_PATH = EVAL_DIR / "queries.json"
EXPLANATIONS_PATH = EVAL_DIR / "explanations.json"

# Данные: Hugging Face, подмножество пар «заголовок — заголовок», зафиксированная ревизия.
DATASET_NAME = "sentence-transformers/stackexchange-duplicates"
DATASET_CONFIG = "title-title-pair"
DATASET_REVISION = "1c9657aec12d9e101667bb9593efcc623c4a68ff"
CATALOG_SIZE = 100_000
N_QUERIES = 50

# Модель: sentence-transformers, зафиксированная ревизия, косинусная близость.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIM = 384
TOP_K = 5

TRITON_MODEL = "faiss_search"
TRITON_URL = os.environ.get("TRITON_URL", "localhost:8000")


def normalize_text(text: str) -> str:
    """Предобработка текста: схлопнуть пробельные символы и обрезать края.

    Применяется и при сборке каталога, и в клиенте перед кодированием запроса.
    Регистр не меняем: токенизатор модели (uncased) сам приводит текст к нижнему регистру.
    """
    return " ".join(text.split())


def dedup_key(text: str) -> str:
    """Ключ уникальности заголовка.

    Модель не различает регистр, поэтому заголовки, которые отличаются только регистром,
    дали бы одинаковые эмбеддинги. Такие варианты считаем одним заголовком.
    """
    return normalize_text(text).casefold()


def stable_hash(text: str) -> str:
    """Детерминированный «случайный» порядок, не зависящий от порядка строк в датасете."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def catalog_digest(ids: Iterable[int], titles: Iterable[str]) -> str:
    """Контрольная сумма содержимого каталога (ID и тексты), а не байтов parquet-файла."""
    digest = hashlib.sha256()
    for item_id, title in zip(ids, titles, strict=True):
        digest.update(f"{int(item_id)}\t{title}\n".encode("utf-8"))
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Catalog:
    """Таблица ID → заголовок, сохранённая рядом с индексом."""

    def __init__(self, path: Path = CATALOG_PATH) -> None:
        self.frame = pd.read_parquet(path)
        self.titles: dict[int, str] = dict(
            zip(self.frame["id"].astype(int), self.frame["title"], strict=True)
        )

    def __len__(self) -> int:
        return len(self.titles)

    def __contains__(self, item_id: int) -> bool:
        return int(item_id) in self.titles

    def __getitem__(self, item_id: int) -> str:
        return self.titles[int(item_id)]


class Encoder:
    """Та же модель и предобработка, что и при сборке индекса."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device=self.device)
        dim = model.get_sentence_embedding_dimension()
        if dim != EMBEDDING_DIM:
            raise RuntimeError(f"Ожидалась размерность {EMBEDDING_DIM}, модель выдаёт {dim}")
        return model

    def encode(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        """Вернуть матрицу [N, 384] float32 с векторами единичной длины."""
        vectors = self.model.encode(
            [normalize_text(text) for text in texts],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

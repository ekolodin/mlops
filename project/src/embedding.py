from collections.abc import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_DIMENSION,
    MAX_SEQUENCE_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
)


def load_embedding_model() -> SentenceTransformer:
    model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device="cpu")
    model.max_seq_length = MAX_SEQUENCE_LENGTH
    return model


def count_truncated_texts(
    model: SentenceTransformer,
    texts: Sequence[str],
    batch_size: int = 512,
) -> int:
    truncated = 0
    for start in range(0, len(texts), batch_size):
        encoded = model.tokenizer(
            list(texts[start : start + batch_size]),
            add_special_tokens=True,
            truncation=False,
            return_length=True,
            verbose=False,
        )
        truncated += sum(
            length > MAX_SEQUENCE_LENGTH for length in encoded["length"]
        )
    return truncated


def encode_texts(
    model: SentenceTransformer,
    texts: Sequence[str],
    batch_size: int = 64,
    show_progress_bar: bool = False,
) -> np.ndarray:
    embeddings = model.encode(
        list(texts),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embeddings with shape (N, {EMBEDDING_DIMENSION}), "
            f"got {embeddings.shape}"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values")
    return embeddings

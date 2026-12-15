import json
from pathlib import Path
from time import perf_counter

import torch
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

with Path("catalog.jsonl").open(encoding="utf-8", newline="\n") as catalog:
    rows = [json.loads(line) for line in catalog]

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    device="cpu",
)

start = perf_counter()
vectors = model.encode(
    [row["description"] for row in rows],
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True,
)
print(f"Эмбеддинги: {vectors.shape}, {perf_counter() - start:.1f} с")

ids = np.array([row["id"] for row in rows], dtype=np.int64)
index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
index.add_with_ids(np.ascontiguousarray(vectors, dtype=np.float32), ids)
faiss.write_index(index, "catalog.faiss")
print(f"catalog.faiss: {index.ntotal} записей")

query = rows[0]["title"]
query_vector = model.encode([query], normalize_embeddings=True)
scores, matches = index.search(query_vector, 5)

by_id = {row["id"]: row for row in rows}
print(f"\nЗаголовок запроса: {query}")
for score, article_id in zip(scores[0], matches[0]):
    print(f"{score:.3f} | id={article_id} | {by_id[article_id]['title']}")
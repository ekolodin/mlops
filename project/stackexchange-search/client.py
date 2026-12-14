"""Клиент поиска: кодирует текст локально и отправляет в Triton только вектор.

Примеры:
    python client.py "How do I compare strings in Java?"
    python client.py --id 417            # взять заголовок из каталога по ID
    python client.py --id 417 --compare-local   # сверить ответ Triton с локальным FAISS
    python client.py "..." --json        # сетевой ответ целиком
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import tritonclient.http as httpclient

from common import (
    EMBEDDING_DIM,
    INDEX_PATH,
    TOP_K,
    TRITON_MODEL,
    TRITON_URL,
    Catalog,
    Encoder,
)


class SearchClient:
    """Обёртка над HTTP-клиентом Triton для модели faiss_search."""

    def __init__(self, url: str = TRITON_URL) -> None:
        self.client = httpclient.InferenceServerClient(url=url)

    def is_ready(self) -> bool:
        return self.client.is_server_ready() and self.client.is_model_ready(TRITON_MODEL)

    def infer(self, vector: np.ndarray) -> httpclient.InferResult:
        vector = np.ascontiguousarray(vector, dtype=np.float32)
        tensor = httpclient.InferInput("EMBEDDING", list(vector.shape), "FP32")
        tensor.set_data_from_numpy(vector)
        # Выходы маленькие, поэтому просим их в JSON: так ответ сервера читается целиком.
        outputs = [
            httpclient.InferRequestedOutput("NEIGHBOR_IDS", binary_data=False),
            httpclient.InferRequestedOutput("SCORES", binary_data=False),
        ]
        return self.client.infer(TRITON_MODEL, inputs=[tensor], outputs=outputs)

    def search(self, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Вернуть (ID [5] int64, близости [5] float32), первым — ближайший."""
        result = self.infer(vector)
        return result.as_numpy("NEIGHBOR_IDS"), result.as_numpy("SCORES")


def local_search(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Тот же поиск в локальном FAISS — для сверки с ответом Triton."""
    import faiss

    index = faiss.read_index(str(INDEX_PATH))
    scores, ids = index.search(vector.reshape(1, -1).astype(np.float32), TOP_K)
    return ids[0], scores[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Поиск похожих вопросов Stack Exchange")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="текст запроса")
    source.add_argument("--id", type=int, help="взять текст запроса из каталога по ID")
    parser.add_argument("--url", default=TRITON_URL, help="адрес HTTP Triton")
    parser.add_argument("--json", action="store_true", help="напечатать сетевой ответ целиком")
    parser.add_argument(
        "--compare-local", action="store_true", help="сравнить с локальным индексом FAISS"
    )
    args = parser.parse_args()

    catalog = Catalog()
    text = catalog[args.id] if args.id is not None else args.text
    vector = Encoder().encode_one(text)
    assert vector.shape == (EMBEDDING_DIM,)

    client = SearchClient(args.url)
    result = client.infer(vector)
    ids, scores = result.as_numpy("NEIGHBOR_IDS"), result.as_numpy("SCORES")

    print(f"Запрос{f' (ID {args.id})' if args.id is not None else ''}: {text}")
    print(f"Ответ {TRITON_MODEL}: NEIGHBOR_IDS {ids.dtype}{list(ids.shape)} = {ids.tolist()}")
    print()
    print(f"{'#':>2}  {'ID':>6}  {'cos':>6}  заголовок")
    for rank, (item_id, score) in enumerate(zip(ids, scores, strict=True), start=1):
        title = catalog[item_id] if item_id in catalog else "<нет в каталоге>"
        print(f"{rank:>2}  {item_id:>6}  {score:6.4f}  {title}")

    if args.json:
        print()
        print(json.dumps(result.get_response(), ensure_ascii=False, indent=2))

    if args.compare_local:
        local_ids, local_scores = local_search(vector)
        same = np.array_equal(ids, local_ids)
        print()
        print(f"Локальный FAISS: {local_ids.tolist()}")
        print(f"ID совпадают: {same}; max |Δcos| = {np.abs(scores - local_scores).max():.2e}")
        if not same:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

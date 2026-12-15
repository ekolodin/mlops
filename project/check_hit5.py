import argparse
import json
from pathlib import Path

from query import DEFAULT_URL, infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, default=Path("hit5_queries.jsonl"))
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()

    with args.queries.open(encoding="utf-8") as file:
        cases = [json.loads(line) for line in file]
    queries = [case["query"] for case in cases]
    if len(cases) != 10 or len(set(queries)) != 10:
        parser.error("Нужно ровно 10 разных запросов")
    if any(not case["expected_ids"] for case in cases):
        parser.error("Для каждого запроса нужен хотя бы один ожидаемый ID")

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        device="cpu",
    )
    embeddings = encoder.encode(queries, normalize_embeddings=True, show_progress_bar=False)

    hits = 0
    for case, embedding in zip(cases, embeddings, strict=True):
        returned_ids = infer(embedding, args.url)
        if len(returned_ids) != 5:
            raise RuntimeError(f"Triton вернул {len(returned_ids)} ID вместо пяти")
        hit = bool(set(case["expected_ids"]).intersection(returned_ids))
        hits += hit
        print(json.dumps({**case, "returned_ids": returned_ids, "hit": hit}, ensure_ascii=False))

    print(f"Hit@5 = {hits}/{len(cases)} = {hits / len(cases):.2f}")


if __name__ == "__main__":
    main()

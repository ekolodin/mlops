import argparse
import json
import random
from collections import Counter
from pathlib import Path

from query import DEFAULT_URL, infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=Path("catalog.jsonl"))
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()

    with args.catalog.open(encoding="utf-8") as file:
        catalog = [json.loads(line) for line in file]
    catalog_ids = {row["id"] for row in catalog}
    if len(catalog) != 100_000 or len(catalog_ids) != len(catalog):
        parser.error("Нужен каталог из 100 000 статей с уникальными ID")

    descriptions = [" ".join(article["description"].split()) for article in catalog]
    description_counts = Counter(descriptions)
    eligible_articles = [
        article
        for article, description in zip(catalog, descriptions, strict=True)
        if description_counts[description] == 1
    ]
    if len(eligible_articles) < 10:
        parser.error("В каталоге меньше 10 статей с уникальными описаниями после нормализации пробелов")
    articles = random.Random(42).sample(eligible_articles, 10)
    print(f"Исключено из выборки из-за совпадения описаний: {len(catalog) - len(eligible_articles)}")

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        device="cpu",
    )
    embeddings = encoder.encode(
        [article["description"] for article in articles],
        normalize_embeddings=True,
    )

    passed = 0
    for article, embedding in zip(articles, embeddings, strict=True):
        expected = article["id"]
        ids = infer(embedding, args.url)
        if len(ids) == 5 and ids[0] == expected and catalog_ids.issuperset(ids):
            passed += 1
            print(f"OK   id={expected} -> {ids}")
        else:
            print(f"FAIL id={expected} -> {ids}")

    print(f"Самопоиск: {passed}/{len(articles)}")
    return 0 if passed == len(articles) else 1


if __name__ == "__main__":
    raise SystemExit(main())

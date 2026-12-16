import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


DEFAULT_URL = "http://127.0.0.1:8500"


def infer(embedding, url):
    payload = {
        "inputs": [
            {
                "name": "EMBEDDING",
                "datatype": "FP32",
                "shape": [len(embedding)],
                "data": embedding.tolist(),
            }
        ]
    }
    request = Request(
        f"{url.rstrip('/')}/v2/models/faiss_search/infer",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)["outputs"][0]["data"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("title")
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        device="cpu",
    )
    embedding = encoder.encode(args.title, normalize_embeddings=True)
    ids = infer(embedding, args.url)
    print("ID:", ids)

    wanted = set(ids)
    records = {}
    with Path("catalog.jsonl").open(encoding="utf-8") as catalog:
        for line in catalog:
            record = json.loads(line)
            record_id = int(record["id"])
            if record_id in wanted:
                records[record_id] = record
                if records.keys() == wanted:
                    break

    for record_id in ids:
        print(json.dumps(records[record_id], ensure_ascii=False))


if __name__ == "__main__":
    main()

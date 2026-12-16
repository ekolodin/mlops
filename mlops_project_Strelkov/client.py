import argparse
import os

import requests

from common import encode, load_model, load_news

URL = os.environ.get("TRITON_URL", "http://127.0.0.1:8000")


def search(vector):
    embedding = {
        "name": "EMBEDDING",
        "shape": [len(vector)],
        "datatype": "FP32",
        "data": vector.tolist(),
    }
    response = requests.post(
        f"{URL}/v2/models/search/infer",
        json={"inputs": [embedding]},
        timeout=10,
    )
    response.raise_for_status()
    output = response.json()["outputs"][0]
    if (output["name"], output["datatype"], output["shape"]) != ("NEIGHBOR_IDS", "INT64", [5]):
        raise ValueError(f"Неожиданный ответ Triton: {output}")
    return output["data"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="Заголовок новости на английском")
    query = parser.parse_args().query
    ids = search(encode(load_model(), [query])[0])
    news = load_news()
    print(query, "->", ids)
    for i in ids:
        print(f"{i}: {news[i]['description']}")

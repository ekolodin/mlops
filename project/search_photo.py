"""Encode a photograph, search Triton, and resolve the returned catalog IDs."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from numpy.typing import NDArray

from embeddings import ImageEmbedder
from prepare_splits import read_photos


def infer_neighbors(url: str, embedding: NDArray[np.float32]) -> list[int]:
    payload = {
        "inputs": [
            {
                "name": "EMBEDDING",
                "shape": list(embedding.shape),
                "datatype": "FP32",
                "data": embedding.tolist(),
            }
        ],
        "outputs": [{"name": "NEIGHBOR_IDS"}],
    }
    request = Request(
        f"{url.rstrip('/')}/v2/models/photo_search/infer",
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        (output,) = json.load(response)["outputs"]

    ids = output["data"]
    if (
        output["name"] != "NEIGHBOR_IDS"
        or output["datatype"] != "INT64"
        or output["shape"] != [5]
        or len(ids) != 5
        or any(type(image_id) is not int for image_id in ids)
    ):
        raise ValueError("Triton returned an invalid NEIGHBOR_IDS tensor")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8511")
    args = parser.parse_args()

    try:
        photos = {photo.image_id: photo for photo in read_photos(args.catalog)}
        vector = ImageEmbedder().embed([args.image])[0]
        ids = infer_neighbors(args.url, vector)
        matches = [
            {
                "image_id": image_id,
                "product_id": photos[image_id].product_id,
                "path": str(args.dataset_dir / photos[image_id].path),
            }
            for image_id in ids
        ]
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        parser.exit(1, f"Triton HTTP {exc.code}: {detail}\n")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps({"query": str(args.image), "neighbor_ids": ids, "matches": matches}, indent=2))


if __name__ == "__main__":
    main()

"""HTTP/JSON V2 клиент Triton и проверки поиска по исходным фотографиям."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from product_search.data import sha256, write_json
from product_search.download import image_path
from product_search.embeddings import read_prepared
from product_search.encoder import ImageEncoder, load_rgb
from product_search.search import search
from product_search.serving import IndexService


class TritonClient:
    def __init__(self, url: str = "http://localhost:8500"):
        self.url = url.rstrip("/")

    def ready(self):
        with urlopen(f"{self.url}/v2/models/product_search/ready", timeout=15):
            pass

    def infer(self, vector: np.ndarray) -> np.ndarray:
        # Keep the shape supplied by the caller: check deliberately sends D-1.
        payload = {
            "inputs": [{"name": "EMBEDDING", "shape": list(vector.shape),
                        "datatype": "FP32", "data": vector.tolist()}],
            "outputs": [{"name": "NEIGHBOR_IDS"}],
        }
        request = Request(
            f"{self.url}/v2/models/product_search/infer",
            data=json.dumps(payload, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        return parse_ids(result)


def parse_ids(result: dict) -> np.ndarray:
    outputs = result.get("outputs", [])
    if len(outputs) != 1:
        raise ValueError("Expected exactly one output")
    output = outputs[0]
    if (output.get("name") != "NEIGHBOR_IDS" or output.get("datatype") != "INT64"
            or output.get("shape") != [5]):
        raise ValueError("Server violated NEIGHBOR_IDS INT64[5] contract")
    values = output.get("data", [])
    if (len(values) != 5 or any(type(value) is not int or value <= 0 for value in values)
            or len(set(values)) != 5):
        raise ValueError("Expected five distinct positive image IDs")
    return np.asarray(values, dtype=np.int64)


def load_context(index_dir: Path, prepared: Path):
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    for name in ("manifest.json", "catalog.csv", "queries.json"):
        if sha256(prepared / name) != manifest["prepared_sha256"][name]:
            raise ValueError(f"Index and prepared data differ: {name}")
    catalog, queries = read_prepared(prepared)
    # Match the index build device as well as model and preprocessing.
    encoder = ImageEncoder.from_pretrained(device=manifest["encoder"]["device"])
    if encoder.description() != manifest["encoder"]:
        raise ValueError("Client encoder/preprocessing differs from index manifest")
    return manifest, catalog, queries, encoder


def encode(encoder: ImageEncoder, path: Path, checksum: str | None = None):
    image = load_rgb(path, checksum)
    try:
        return encoder.encode_images([image])[0]
    finally:
        image.close()


def query_image(image: Path, prepared: Path, index_dir: Path, client: TritonClient):
    client.ready()
    manifest, catalog, _, encoder = load_context(index_dir, prepared)
    checksum = sha256(image)
    vector = encode(encoder, image, checksum)
    ids = client.infer(vector)
    by_id = {row["image_id"]: row for row in catalog}
    if any(int(identifier) not in by_id for identifier in ids):
        raise ValueError("Server returned an ID outside the selected catalog")
    return {
        "image": str(image), "image_sha256": checksum,
        "server_url": client.url,
        "expected_index_sha256": manifest["index_sha256"],
        "neighbor_ids": ids.tolist(),
        "neighbors": [by_id[int(identifier)] for identifier in ids],
    }


def check_server(root: Path, prepared: Path, index_dir: Path, client: TritonClient):
    """Проверяет сервер, заново кодируя фото без чтения сохранённых эмбеддингов."""
    import torch

    torch.set_num_threads(4)
    client.ready()
    manifest, catalog, queries, encoder = load_context(index_dir, prepared)
    if len(catalog) < 10 or len(queries) < 10:
        raise ValueError("Need at least ten catalog images and ten new queries")
    service = IndexService(index_dir, encoder.dimension)
    valid_ids = {row["image_id"] for row in catalog}
    rows, skipped = [], []

    def compare(vector):
        local = service.infer(vector)
        remote = client.infer(vector)
        if any(int(identifier) not in valid_ids for identifier in remote):
            raise ValueError("Server returned an ID outside catalog")
        return remote, bool(np.array_equal(local, remote))

    first_vector = None
    for row in catalog:
        vector = encode(encoder, image_path(root, row["path"]), row["sha256"])
        local_scores, _ = search(service.index, vector[None, :], k=5)
        if abs(local_scores[0, 0] - local_scores[0, 1]) <= 1e-6:
            skipped.append(row["image_id"])
            continue
        remote, same = compare(vector)
        if first_vector is None:
            first_vector = vector
        rows.append({"image_id": row["image_id"], "neighbor_ids": remote.tolist(),
                     "top1_matches": int(remote[0]) == row["image_id"],
                     "matches_local": same})
        print(f"Raw-image self check: {len(rows)}/10", flush=True)
        if len(rows) == 10:
            break
    if len(rows) < 10:
        raise ValueError("Not enough unambiguous self-search examples")

    rejected, error_text = False, None
    try:
        client.infer(first_vector[:-1])
    except HTTPError as error:
        error_text = error.read().decode("utf-8", errors="replace")
        rejected = error.code == 400
    # A valid request must work immediately after the malformed request.
    _, recovered = compare(first_vector)
    query_results = []
    for row in queries:
        expected = {item["image_id"] for item in catalog
                    if int(item["product_id"]) == int(row["product_id"])}
        if not expected or expected != set(row["expected_image_ids"]):
            raise ValueError(f"Incorrect query labels: {row['image_id']}")
        vector = encode(encoder, image_path(root, row["path"]), row["sha256"])
        remote, same = compare(vector)
        query_results.append({
            "query_id": row["image_id"], "neighbor_ids": remote.tolist(),
            "expected_image_ids": sorted(expected),
            "hit": bool(set(remote) & expected), "matches_local": same,
        })
        print(f"Raw-image query check: {len(query_results)}/{len(queries)}", flush=True)
    passed = (
        all(row["top1_matches"] and row["matches_local"] for row in rows)
        and rejected and recovered and all(row["matches_local"] for row in query_results)
    )
    return {
        "passed": passed, "server_url": client.url,
        "catalog_size": len(catalog), "self_checks": rows,
        "skipped_near_ties": skipped,
        "wrong_dimension_rejected": rejected, "rejection_message": error_text,
        "valid_request_after_error": recovered,
        "query_count": len(query_results),
        "hits": sum(row["hit"] for row in query_results),
        "hit_at_5": sum(row["hit"] for row in query_results) / len(query_results),
        "query_results": query_results,
        "expected_index_sha256": manifest["index_sha256"],
        "index_manifest_sha256": sha256(index_dir / "manifest.json"),
        "prepared_manifest_sha256": sha256(prepared / "manifest.json"),
        "encoder": encoder.description(),
        "scope": "fresh raw images through HTTP Triton; current catalog size only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["query", "check"])
    parser.add_argument("--url", default="http://localhost:8500")
    parser.add_argument("--index", type=Path, default=Path("artifacts/index-multiview"))
    parser.add_argument("--prepared", type=Path, default=Path("artifacts/prototype-multiview"))
    parser.add_argument("--root", type=Path, default=Path("data/raw/official/Stanford_Online_Products"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new filename")
    if args.action == "query" and args.image is None:
        parser.error("query requires --image")
    try:
        client = TritonClient(args.url)
        if args.action == "query":
            result = query_image(args.image, args.prepared, args.index, client)
        else:
            result = check_server(args.root, args.prepared, args.index, client)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Client failed: {error}\n")
    keys = ("passed", "catalog_size", "hits", "query_count", "hit_at_5",
            "wrong_dimension_rejected", "valid_request_after_error", "neighbor_ids")
    print(json.dumps({key: result[key] for key in keys if key in result}, indent=2))
    print(f"Report: {args.output}")
    if result.get("passed") is False:
        parser.exit(1, "Server checks failed; inspect the saved report.\n")


if __name__ == "__main__":
    main()

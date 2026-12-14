"""Evaluate the full Stanford Online Products catalog through Triton."""

import argparse
import json
from collections import defaultdict
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from urllib.error import HTTPError

import faiss
import numpy as np

from embeddings import EMBEDDING_DIM, ImageEmbedder
from prepare_splits import read_photos
from search_photo import infer_neighbors


SELF_MATCH_MARGIN = 1e-6


def load_queries(path, catalog):
    queries = json.loads(path.read_text(encoding="utf-8"))
    query_ids = {query["image_id"] for query in queries}
    query_hashes = {query["rgb_sha256"] for query in queries}
    if len(queries) < 10 or len(query_ids) != len(queries) or len(query_hashes) != len(queries):
        raise ValueError("At least ten distinct held-out photographs are required")
    if query_ids.intersection(catalog) or query_hashes.intersection(
        photo.rgb_sha256 for photo in catalog.values()
    ):
        raise ValueError("A held-out photo or its exact RGB duplicate is in the index catalog")

    ids_by_product = defaultdict(set)
    for photo in catalog.values():
        ids_by_product[photo.product_id].add(photo.image_id)
    for query in queries:
        expected = query["expected_ids"]
        if (
            not expected
            or set(expected) != ids_by_product[query["product_id"]]
            or not query["reason"]
        ):
            raise ValueError(f"Invalid expected IDs for query {query['image_id']}")
    return queries


def checked_neighbors(url, vector, catalog):
    ids = infer_neighbors(url, vector)
    if len(set(ids)) != 5 or any(image_id not in catalog for image_id in ids):
        raise ValueError(f"Triton returned duplicate or unknown catalog IDs: {ids}")
    return ids


def check_known_photos(url, dataset_dir, catalog, index, embedder):
    selected = []
    skipped_ties = []
    ordered = sorted(catalog.values(), key=attrgetter("category_id", "image_id"))
    for category_id, photos in groupby(ordered, key=attrgetter("category_id")):
        for photo in photos:
            vector = embedder.embed([dataset_dir / photo.path])[0]
            scores, local_ids = index.search(vector[None], 2)
            margin = float(scores[0, 0] - scores[0, 1])
            if margin <= SELF_MATCH_MARGIN:
                skipped_ties.append(photo.image_id)
                continue
            if local_ids[0, 0] != photo.image_id:
                raise ValueError(f"Local FAISS ranks {local_ids[0, 0]} before {photo.image_id}")
            selected.append((photo, vector, margin))
            break
        else:
            raise ValueError(f"No unique self-match found in category {category_id}")

    if len(selected) < 10:
        raise ValueError("At least ten known photos are required")

    results = []
    for photo, vector, margin in selected:
        ids = checked_neighbors(url, vector, catalog)
        if ids[0] != photo.image_id:
            raise ValueError(f"Known photo {photo.image_id} returned {ids}; local FAISS found it first")
        results.append({"image_id": photo.image_id, "neighbor_ids": ids, "local_top_margin": margin})

    return results, skipped_ties, selected[0][1]


def check_invalid_shape(url, vector, catalog, expected_first):
    try:
        infer_neighbors(url, vector[:-1])
    except HTTPError as exc:
        detail = json.load(exc)["error"]
        if (
            exc.code != 400
            or "unexpected shape" not in detail
            or f"got [{EMBEDDING_DIM - 1}]" not in detail
        ):
            raise ValueError(f"Unexpected response to wrong dimensions: HTTP {exc.code}: {detail}") from exc
    else:
        raise ValueError("Triton accepted an embedding with the wrong dimension")

    ids = checked_neighbors(url, vector, catalog)
    if ids[0] != expected_first:
        raise ValueError(f"Unexpected result after rejected request: {ids}")
    return {"http_status": 400, "error": detail, "next_neighbor_ids": ids}


def evaluate(catalog_path, queries_path, index_path, dataset_dir, url):
    catalog = {photo.image_id: photo for photo in read_photos(catalog_path)}
    index = faiss.read_index(str(index_path))
    if (
        len(catalog) != 100_000
        or not isinstance(index, faiss.IndexIDMap2)
        or not isinstance(faiss.downcast_index(index.index), faiss.IndexFlatIP)
        or index.d != EMBEDDING_DIM
        or not np.array_equal(np.sort(faiss.vector_to_array(index.id_map)), sorted(catalog))
    ):
        raise ValueError("The complete FAISS index and its 100,000-photo catalog must match")

    queries = load_queries(queries_path, catalog)
    embedder = ImageEmbedder()
    known, skipped_ties, retry_vector = check_known_photos(url, dataset_dir, catalog, index, embedder)
    shape_check = check_invalid_shape(url, retry_vector, catalog, known[0]["image_id"])

    held_out = []
    vectors = embedder.embed([dataset_dir / query["path"] for query in queries])
    for query, vector in zip(queries, vectors, strict=True):
        ids = checked_neighbors(url, vector, catalog)
        held_out.append(
            {
                "image_id": query["image_id"],
                "expected_ids": query["expected_ids"],
                "neighbor_ids": ids,
                "hit": bool(set(query["expected_ids"]).intersection(ids)),
            }
        )

    hits = sum(result["hit"] for result in held_out)
    return {
        "known_photos": known,
        "skipped_ties": skipped_ties,
        "wrong_dimension": shape_check,
        "held_out_queries": held_out,
        "hits": hits,
        "hit_at_5": hits / len(held_out),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8511")
    args = parser.parse_args()
    try:
        results = evaluate(args.catalog, args.queries, args.index, args.dataset_dir, args.url)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        parser.exit(1, f"Triton HTTP {exc.code}: {detail}\n")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

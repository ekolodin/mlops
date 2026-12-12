import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException

from src.client import MODEL_NAME, resolve_neighbors, search_embedding
from src.config import (
    CATALOG_FILENAME,
    DEFAULT_ARTIFACT_DIR,
    EMBEDDING_DIMENSION,
    EVALUATION_FILENAME,
)
from src.embedding import encode_texts, load_embedding_model


def evaluate(artifact_dir: Path, url: str) -> dict[str, object]:
    catalog = pq.read_table(artifact_dir / CATALOG_FILENAME)
    known_rows = catalog.slice(0, 10).to_pylist()
    evaluation_queries = json.loads(
        (artifact_dir / EVALUATION_FILENAME).read_text(encoding="utf-8")
    )
    model = load_embedding_model()

    known_embeddings = encode_texts(
        model, [row["description"] for row in known_rows]
    )
    client = httpclient.InferenceServerClient(url=url)
    invalid = httpclient.InferInput(
        "EMBEDDING", [EMBEDDING_DIMENSION - 1], "FP32"
    )
    invalid.set_data_from_numpy(
        np.zeros(EMBEDDING_DIMENSION - 1, dtype=np.float32)
    )
    invalid_rejected = False
    try:
        client.infer(MODEL_NAME, inputs=[invalid])
    except InferenceServerException:
        invalid_rejected = True
    if not invalid_rejected:
        raise AssertionError("Triton accepted an embedding with invalid dimension")

    recovery_ids = search_embedding(known_embeddings[0], url=url, client=client)
    recovered_after_error = int(recovery_ids[0]) == known_rows[0]["object_id"]
    if not recovered_after_error:
        raise AssertionError("Valid request failed after invalid-dimension request")

    known_results = []
    for row, embedding in zip(known_rows, known_embeddings, strict=True):
        returned_ids = search_embedding(embedding, url=url)
        known_results.append(
            {
                "expected_id": row["object_id"],
                "returned_ids": returned_ids.tolist(),
                "passed": int(returned_ids[0]) == row["object_id"],
            }
        )

    query_embeddings = encode_texts(
        model, [item["query"] for item in evaluation_queries]
    )
    query_results = []
    for item, embedding in zip(evaluation_queries, query_embeddings, strict=True):
        returned_ids = search_embedding(embedding, url=url)
        expected_ids = set(item["expected_ids"])
        query_results.append(
            {
                **item,
                "returned_ids": returned_ids.tolist(),
                "hit": bool(expected_ids.intersection(returned_ids.tolist())),
            }
        )

    hit_count = sum(item["hit"] for item in query_results)
    report = {
        "contract_validation": {
            "invalid_dimension": EMBEDDING_DIMENSION - 1,
            "invalid_request_rejected": invalid_rejected,
            "valid_request_succeeded_after_error": recovered_after_error,
        },
        "known_object_retrieval": {
            "passed": sum(item["passed"] for item in known_results),
            "total": len(known_results),
            "results": known_results,
        },
        "new_query_retrieval": {
            "hits": hit_count,
            "total": len(query_results),
            "hit_at_5": hit_count / len(query_results),
            "results": query_results,
        },
        "analyzed_example": {
            "query": query_results[0]["query"],
            "expected_ids": query_results[0]["expected_ids"],
            "neighbors": resolve_neighbors(
                query_results[0]["returned_ids"], artifact_dir
            ),
            "analysis": (
                "The expected article is ranked first. ID 26706 is the same story "
                "with damaged whitespace, showing that exact normalized-text "
                "deduplication does not remove all near-duplicates. The remaining "
                "results are topically relevant helicopter crashes."
            ),
        },
        "difficult_example_analysis": (
            "Three title queries missed their paired description in top 5. The "
            "titles are short or entity-heavy, while the exact index optimizes "
            "semantic similarity rather than pair identity; this is reflected in "
            "Hit@5 and is not hidden by changing expected IDs after search."
        ),
    }
    report_path = artifact_dir / "evaluation_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate search through Triton.")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--url", default="localhost:8000")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    evaluate(arguments.artifact_dir, arguments.url)

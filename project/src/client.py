import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tritonclient.http as httpclient

from src.config import (
    CATALOG_FILENAME,
    DEFAULT_ARTIFACT_DIR,
    EMBEDDING_DIMENSION,
    NEIGHBOR_COUNT,
)
from src.embedding import encode_texts, load_embedding_model

MODEL_NAME = "similarity_search"


def search_embedding(
    embedding: np.ndarray,
    url: str = "localhost:8000",
    client: httpclient.InferenceServerClient | None = None,
) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32)
    if vector.shape != (EMBEDDING_DIMENSION,):
        raise ValueError(
            f"Expected embedding shape ({EMBEDDING_DIMENSION},), got {vector.shape}"
        )

    triton_client = client or httpclient.InferenceServerClient(url=url)
    request_input = httpclient.InferInput(
        "EMBEDDING", [EMBEDDING_DIMENSION], "FP32"
    )
    request_input.set_data_from_numpy(vector)
    requested_output = httpclient.InferRequestedOutput("NEIGHBOR_IDS")
    response = triton_client.infer(
        MODEL_NAME,
        inputs=[request_input],
        outputs=[requested_output],
    )
    neighbor_ids = response.as_numpy("NEIGHBOR_IDS")
    if neighbor_ids is None:
        raise RuntimeError("Triton response does not contain NEIGHBOR_IDS")
    neighbor_ids = np.asarray(neighbor_ids)
    if neighbor_ids.shape != (NEIGHBOR_COUNT,) or neighbor_ids.dtype != np.int64:
        raise RuntimeError(
            f"Unexpected Triton output: shape={neighbor_ids.shape}, "
            f"dtype={neighbor_ids.dtype}"
        )
    return neighbor_ids


def search_text(text: str, url: str = "localhost:8000") -> np.ndarray:
    model = load_embedding_model()
    embedding = encode_texts(model, [text])[0]
    return search_embedding(embedding, url=url)


def resolve_neighbors(neighbor_ids: np.ndarray, artifact_dir: Path) -> list[dict[str, object]]:
    catalog = pq.read_table(artifact_dir / CATALOG_FILENAME).to_pylist()
    by_id = {row["object_id"]: row for row in catalog}
    missing = [int(object_id) for object_id in neighbor_ids if int(object_id) not in by_id]
    if missing:
        raise KeyError(f"Neighbor IDs are absent from the catalog: {missing}")
    return [by_id[int(object_id)] for object_id in neighbor_ids]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search AG News through Triton.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    ids = search_text(arguments.text, arguments.url)
    result = {
        "query": arguments.text,
        "neighbor_ids": ids.tolist(),
        "neighbors": resolve_neighbors(ids, arguments.artifact_dir),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

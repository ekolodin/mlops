from pathlib import Path

DATASET_NAME = "sentence-transformers/agnews"
DATASET_CONFIG = "pair"
DATASET_SPLIT = "train"
DATASET_REVISION = "e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIMENSION = 384
MAX_SEQUENCE_LENGTH = 256
NEIGHBOR_COUNT = 5

DEFAULT_ARTIFACT_DIR = Path("artifacts")
CATALOG_FILENAME = "catalog.parquet"
EMBEDDINGS_FILENAME = "embeddings.npy"
INDEX_FILENAME = "index.faiss"
MANIFEST_FILENAME = "manifest.json"
EVALUATION_FILENAME = "evaluation_queries.json"

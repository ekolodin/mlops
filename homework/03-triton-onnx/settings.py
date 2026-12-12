"""The model revision and public tensor contract are fixed for every script."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEQ_LEN = 128
EMBED_DIM = 384
MAX_BATCH = 512
MODEL_DIR = ROOT / "artifacts" / "hf_model"
TOKENIZER_DIR = ROOT / "model_repository" / "text_preprocess" / "1" / "tokenizer"
ONNX_PATH = ROOT / "model_repository" / "text_encoder" / "1" / "model.onnx"
ENSEMBLE = "ensemble"

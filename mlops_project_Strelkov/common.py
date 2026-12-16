import csv
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

DATA = Path("data")


def load_news():
    with (DATA / "news.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_model():
    tokenizer = Tokenizer.from_file(str(DATA / "model/tokenizer.json"))
    weights = load_file(DATA / "model/model.safetensors")["embeddings"]
    return tokenizer, weights


def encode(model, texts):
    tokenizer, weights = model
    tokens = tokenizer.encode_batch(texts, add_special_tokens=False)
    if any(not row.ids for row in tokens):
        raise ValueError("Пустой текст")
    vectors = np.stack([weights[row.ids].mean(axis=0) for row in tokens])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

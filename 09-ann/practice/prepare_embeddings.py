"""Скачать CLINC150 и сохранить эмбеддинги для сравнения ANN-индексов."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

SEED = 42
DATA_REVISION = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DATA_URL = (
    "https://raw.githubusercontent.com/clinc/oos-eval/"
    f"{DATA_REVISION}/data/data_full.json"
)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "artifacts"


def load_splits():
    """Сохранить исходные splits и убрать буквальные пересечения текстов."""
    with urlopen(DATA_URL, timeout=60) as response:
        data = json.load(response)
    columns = ["text", "intent"]
    base = pd.DataFrame(data["train"], columns=columns)
    valid = pd.DataFrame(data["val"], columns=columns)
    test = pd.DataFrame(data["test"], columns=columns)

    base = base.drop_duplicates("text").reset_index(drop=True)
    valid = valid[~valid.text.isin(base.text)].drop_duplicates("text")
    test = test[~test.text.isin(pd.concat([base.text, valid.text]))]
    test = test.drop_duplicates("text")
    # По 2 запроса на интент для настройки и по 4 для итоговой проверки.
    valid = valid.groupby("intent").sample(n=2, random_state=SEED)
    test = test.groupby("intent").sample(n=4, random_state=SEED)
    valid = valid.sample(frac=1, random_state=SEED).reset_index(drop=True)
    test = test.sample(frac=1, random_state=SEED).reset_index(drop=True)

    assert not set(base.text) & set(valid.text)
    assert not set(base.text) & set(test.text)
    assert not set(valid.text) & set(test.text)
    return {"base": base, "valid": valid, "test": test}


def encode_split(model, frame):
    """Получить float32-векторы длины 1: L2 и cosine дадут одинаковый порядок."""
    vectors = model.encode(
        frame.text.tolist(),
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    assert vectors.shape == (len(frame), 384)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA недоступна. Используйте --device cpu.")

    torch.set_num_threads(2)
    splits = load_splits()
    model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device=device)
    print(f"Модель: {MODEL_ID}; устройство: {device}")

    arrays = {}
    for name, frame in splits.items():
        print(f"{name}: {len(frame)} текстов")
        arrays[f"x_{name}"] = encode_split(model, frame)
        # Unicode-массивы позволяют читать архив без pickle.
        arrays[f"text_{name}"] = frame.text.to_numpy(dtype=str)
        arrays[f"y_{name}"] = frame.intent.to_numpy(dtype=str)

    args.data_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.data_dir / "embeddings.npz", **arrays)
    metadata = {
        "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "data_revision": DATA_REVISION, "seed": SEED, "device": device,
        "sizes": {name: len(frame) for name, frame in splits.items()},
        "versions": {name: version(name) for name in
                     ["numpy", "torch", "sentence-transformers", "transformers"]},
    }
    (args.data_dir / "embeddings.json").write_text(json.dumps(metadata, indent=2))
    print(f"Сохранено: {args.data_dir / 'embeddings.npz'}")


if __name__ == "__main__":
    main()

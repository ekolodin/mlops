"""Сверить ответ ансамбля Triton с локальной предобработкой и ONNX Runtime.

Контрольный пример берётся из perf/inputs.json — тот же текст, что и в нагрузочном
тесте. Локально текст токенизируется через transformers.AutoTokenizer той же
ревизии (независимая реализация от tokenizers в Python-бэкенде), затем
прогоняется через тот же model.onnx. При расхождении скрипт завершается с ошибкой.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient
from transformers import AutoTokenizer

from export import MAX_LENGTH, MODEL_ID, ONNX_PATH, REVISION

ENSEMBLE = "minilm-ensemble"
EMBEDDING_DIM = 384
INPUTS_PATH = Path(__file__).parent / "perf/inputs.json"


def control_text():
    data = json.loads(INPUTS_PATH.read_text(encoding="utf-8"))
    return data["data"][0]["TEXT"]["content"][0]


def local_embedding(text):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    batch = tokenizer([text], truncation=True, max_length=MAX_LENGTH, return_tensors="np")
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    inputs = {
        "TOKEN_IDS": batch["input_ids"].astype(np.int64),
        "ATTENTION_MASK": batch["attention_mask"].astype(np.int64),
    }
    embedding, = session.run(["EMBEDDING"], inputs)
    return embedding


def triton_embedding(url, text):
    with httpclient.InferenceServerClient(url=url, connection_timeout=10, network_timeout=60) as client:
        if not client.is_model_ready(ENSEMBLE):
            raise RuntimeError(f"Ансамбль {ENSEMBLE} не готов на {url}")
        text_input = httpclient.InferInput("TEXT", [1], "BYTES")
        text_input.set_data_from_numpy(np.array([text.encode("utf-8")], dtype=object))
        response = client.infer(
            ENSEMBLE, inputs=[text_input], outputs=[httpclient.InferRequestedOutput("EMBEDDING")],
        )
        return response.as_numpy("EMBEDDING")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args()

    text = control_text()
    print(f"Контрольный текст: {text!r}")
    expected = local_embedding(text)
    actual = triton_embedding(args.url, text)

    if actual.shape != (1, EMBEDDING_DIM) or expected.shape != (1, EMBEDDING_DIM):
        sys.exit(f"ОШИБКА формы: Triton {actual.shape}, локально {expected.shape}, ждали (1, {EMBEDDING_DIM})")
    if not np.isfinite(actual).all():
        sys.exit("ОШИБКА: в ответе Triton есть NaN или бесконечность")

    max_error = float(np.max(np.abs(actual - expected)))
    cosine = float(np.dot(actual[0], expected[0]) / (np.linalg.norm(actual) * np.linalg.norm(expected)))
    print(f"Форма {actual.shape}, первые координаты {np.round(actual[0, :5], 5)}")
    print(f"Максимальная абсолютная ошибка: {max_error:.2e}, косинус: {cosine:.8f}")
    try:
        np.testing.assert_allclose(actual, expected, rtol=args.rtol, atol=args.atol)
    except AssertionError as exc:
        sys.exit(f"ОШИБКА: ответ Triton расходится с локальным расчётом\n{exc}")
    print("OK: ответ Triton совпадает с локальной предобработкой + ONNX Runtime")


if __name__ == "__main__":
    main()

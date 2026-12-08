"""Сверка ансамбля Triton с локальной предобработкой и ONNX Runtime на контрольном примере.

Запуск (Triton должен быть поднят):  python sanity_check.py [--url localhost:8000]
При расхождении формы или координат завершается с ненулевым кодом.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient
from transformers import AutoTokenizer

HERE = Path(__file__).parent
CONTROL_INPUT = HERE / "control_input.txt"
TOKENIZER_DIR = HERE / "model_repository" / "preprocess" / "1" / "tokenizer"
ONNX_PATH = HERE / "model_repository" / "encoder" / "1" / "model.onnx"
ENSEMBLE = "embedder"
MAX_SEQ_LEN = 256  # как в export.py и model_repository/preprocess/1/model.py
RTOL, ATOL = 1e-3, 1e-4  # те же допуски, что в check_export.py


def triton_embedding(url: str, text: str) -> np.ndarray:
    client = httpclient.InferenceServerClient(url=url)
    if not client.is_model_ready(ENSEMBLE):
        raise RuntimeError(f"Модель {ENSEMBLE} не готова на {url}")
    text_input = httpclient.InferInput("TEXT", [1, 1], "BYTES")
    text_input.set_data_from_numpy(np.array([[text.encode("utf-8")]], dtype=object))
    result = client.infer(ENSEMBLE, [text_input], outputs=[httpclient.InferRequestedOutput("EMBEDDING")])
    return result.as_numpy("EMBEDDING")


def local_embedding(text: str) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    tokens = tokenizer([text], padding=True, truncation=True, max_length=MAX_SEQ_LEN, return_tensors="np")
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    inputs = {
        "TOKEN_IDS": tokens["input_ids"].astype(np.int64),
        "ATTENTION_MASK": tokens["attention_mask"].astype(np.int64),
    }
    embedding, = session.run(["EMBEDDING"], inputs)
    return embedding


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:8000")
    args = parser.parse_args()

    text = CONTROL_INPUT.read_text(encoding="utf-8").strip()
    remote = triton_embedding(args.url, text)
    local = local_embedding(text)
    print(f"Контрольный вход: {text!r}")
    print(f"Triton: {remote.shape} {remote.dtype}, локально: {local.shape} {local.dtype}")

    if remote.shape != local.shape or remote.shape != (1, 384):
        print(f"ОШИБКА: формы не совпали (Triton {remote.shape}, локально {local.shape}, ожидали (1, 384))")
        return 1
    max_error = float(np.max(np.abs(remote - local)))
    print(f"Максимальная абсолютная ошибка: {max_error:.2e}")
    try:
        np.testing.assert_allclose(remote, local, rtol=RTOL, atol=ATOL)
    except AssertionError as exc:
        print(f"ОШИБКА: координаты расходятся\n{exc}")
        return 1
    print("OK: ответ Triton совпадает с локальной предобработкой и ONNX Runtime")
    return 0


if __name__ == "__main__":
    sys.exit(main())

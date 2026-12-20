"""Сверить ответ ансамбля Triton с локальной токенизацией и ONNX Runtime на контрольном тексте.

При расхождении формы или координат скрипт завершается с ошибкой.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient
from transformers import AutoTokenizer

from check_export import check_export
from export import MAX_LENGTH, MODEL_ID, ONNX_PATH, REVISION

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("--model", default="minilm-ensemble")
    parser.add_argument("--text", type=Path, default=ROOT / "sample.txt")
    args = parser.parse_args()

    text = args.text.read_text(encoding="utf-8").strip()

    client = httpclient.InferenceServerClient(url=args.url)
    if not client.is_model_ready(args.model):
        sys.exit(f"Модель {args.model} не готова на {args.url}")
    request = httpclient.InferInput("TEXT", [1], "BYTES")
    request.set_data_from_numpy(np.array([text.encode("utf-8")], dtype=object))
    result = client.infer(args.model, [request], outputs=[httpclient.InferRequestedOutput("EMBEDDING")])
    served = result.as_numpy("EMBEDDING")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    batch = tokenizer([text], truncation=True, max_length=MAX_LENGTH, return_tensors="np")
    inputs = {"TOKEN_IDS": batch["input_ids"].astype(np.int64),
              "ATTENTION_MASK": batch["attention_mask"].astype(np.int64)}
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    try:
        max_error = check_export(session, inputs, served)
    except (AssertionError, ValueError) as exc:
        sys.exit(f"Ответ Triton расходится с локальным ONNX Runtime: {exc}")
    print(f"Текст: {text!r}, токенов: {inputs['TOKEN_IDS'].shape[1]}")
    print(f"Форма ответа Triton: {served.shape}, норма: {np.linalg.norm(served):.6f}")
    print(f"Максимальная абсолютная ошибка Triton vs локальный ONNX Runtime: {max_error:.2e}")
    print("OK")


if __name__ == "__main__":
    main()

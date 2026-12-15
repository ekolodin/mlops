"""Проверка ансамбля Triton. Любое расхождение или непойманный сбой -> exit code 1.

Что проверяется:
  1. Корректные изображения (разные размеры/пропорции/форматы/режимы): ответ ансамбля == локальная предобработка + ONNX Runtime.
  2. Батч B=4 одним запросом: каждая строка == локальный результат для своей картинки.
  3. Неверные входы (плохой base64, не картинка, обрезанный JPEG, PNG с битой CRC): ответ содержит
     «Invalid image input». Любой другой сбой сервера проверку не проходит. После ошибок сервис остаётся готов.

Запуск: python sanity_check.py [--url localhost:8000] [--model ensemble]   (или переменная TRITON_URL)
"""

import argparse
import base64
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException

from cases import invalid_inputs, valid_images

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "model_repository/preprocess/1"))
from preprocessing import prepare_image  # noqa: E402

DIM = 1024
failures = []


def check(name, ok, details):
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {details}")
    if not ok:
        failures.append(name)


def infer(client, model, items):
    """Отправляет len(items) картинок (base64-строки) одним запросом, возвращает [N, 1024]."""
    data = np.array([[item] for item in items], dtype=np.object_)  # [N, 1]
    inp = httpclient.InferInput("IMAGE_B64", list(data.shape), "BYTES")
    inp.set_data_from_numpy(data)
    return client.infer(model, [inp]).as_numpy("EMBEDDING")


def compare(name, actual, expected):
    shape_ok = actual.shape == expected.shape
    error = float(np.max(np.abs(actual - expected))) if shape_ok else float("inf")
    close = shape_ok and bool(np.allclose(actual, expected, rtol=1e-3, atol=1e-4))
    check(name, close, f"форма {actual.shape}, макс. абс. ошибка Triton vs локально {error:.2e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.getenv("TRITON_URL", "localhost:8000"), help="адрес Triton HTTP (по умолчанию localhost:8000)")
    parser.add_argument("--model", default="ensemble", help="имя ансамбля")
    args = parser.parse_args()

    session = ort.InferenceSession(str(HERE / "model_repository/encoder/1/model.onnx"), providers=["CPUExecutionProvider"])
    local = lambda raw: session.run(None, {"PIXELS": prepare_image(base64.b64encode(raw))})[0]  # noqa: E731
    client = httpclient.InferenceServerClient(args.url)
    images = valid_images()
    b64 = {name: base64.b64encode(raw).decode() for name, raw in images.items()}
    print(f"Triton: {args.url}, модель: {args.model}")

    # 1. По одной картинке.
    for name, raw in images.items():
        compare(f"B=1 {name}", infer(client, args.model, [b64[name]]), local(raw))

    # 2. Батч B=4 одним запросом.
    names = list(images)[:4]
    batch = infer(client, args.model, [b64[n] for n in names])
    compare("B=4 один запрос", batch, np.concatenate([local(images[n]) for n in names]))

    # 3. Неверные входы: ошибка python-бэкенда про неверную картинку, а не любой сбой сервера.
    for name, text in invalid_inputs().items():
        try:
            infer(client, args.model, [text])
        except InferenceServerException as error:
            message = str(error)
            check(
                f"ошибка на входе: {name}",
                "Invalid image input" in message,
                f"отклонён ({message[:70]!r})",
            )
        else:
            check(f"ошибка на входе: {name}", False, "ответ получен, а ожидалась ошибка")
    # Одна плохая картинка в батче из двух -> весь запрос с ошибкой, но не падение.
    try:
        infer(client, args.model, [b64[names[0]], "%%%"])
    except InferenceServerException as error:
        message = str(error)
        check("плохая картинка в батче B=2", "Invalid image input" in message, "запрос отклонён целиком")
    else:
        check("плохая картинка в батче B=2", False, "ответ получен, а ожидалась ошибка")

    # 4. После ошибок сервис жив и отвечает правильно.
    check("после ошибок: ensemble ready", client.is_model_ready(args.model), "ready")
    compare("после ошибок: cats.jpg", infer(client, args.model, [b64[names[0]]]), local(images[names[0]]))

    if failures:
        sys.exit(f"FAILED: {len(failures)} проверок: {failures}")
    print("ALL OK")


if __name__ == "__main__":
    main()

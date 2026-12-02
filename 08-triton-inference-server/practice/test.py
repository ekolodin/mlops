"""Клиент Triton. Запросить выбранную ветку ансамбля и измерить задержку."""

import argparse
import base64
from pathlib import Path
from time import perf_counter

import numpy as np
import tritonclient.http as httpclient


def compare_embeddings(reference, candidate):
    """Показать расхождение координат и косинус между двумя эмбеддингами."""
    left, right = reference.ravel(), candidate.ravel()
    cosine = np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))
    print("Максимальная разница:", np.max(np.abs(left - right)))
    print("Косинус:", cosine)


def request_embedding(client, image_input, output_name):
    """Запросить один выход ансамбля, чтобы выполнить только нужную ветку."""
    response = client.infer(
        model_name="ensemble-embedders",
        inputs=[image_input],
        outputs=[httpclient.InferRequestedOutput(output_name)],
    )
    vector = response.as_numpy(output_name)
    assert vector.shape == (1, 768) and np.isfinite(vector).all()
    return vector


def measure(client, image_input, output_name):
    """Измерить полную задержку 20 последовательных запросов после прогрева."""
    for _ in range(3):
        request_embedding(client, image_input, output_name)
    times_ms = []
    for _ in range(20):
        started = perf_counter()
        request_embedding(client, image_input, output_name)
        times_ms.append((perf_counter() - started) * 1000)
    return np.median(times_ms), np.percentile(times_ms, 95), 1000 / np.mean(times_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend", nargs="?", default="all", choices=["onnx", "mlx", "trt", "both", "all"],
        help="both — ONNX и MLX; all — все выходы запущенного ансамбля",
    )
    parser.add_argument("--profile", action="store_true", help="Вывести таблицу задержек")
    args = parser.parse_args()

    encoded = base64.b64encode(Path(__file__).with_name("img.jpeg").read_bytes()).decode("utf-8")
    image_input = httpclient.InferInput("IMAGE_B64", [1], "BYTES")
    image_input.set_data_from_numpy(np.array([encoded], dtype=object))

    with httpclient.InferenceServerClient(
        url="localhost:8500", connection_timeout=10, network_timeout=180,
    ) as client:
        assert client.is_model_ready("ensemble-embedders"), "Ансамбль ещё не готов"
        metadata = client.get_model_metadata("ensemble-embedders")
        available = [output["name"] for output in metadata["outputs"]]
        choices = {
            "onnx": ["EMBEDDING_ONNX"],
            "mlx": ["EMBEDDING_MLX"],
            "trt": ["EMBEDDING_TRT"],
            "both": ["EMBEDDING_ONNX", "EMBEDDING_MLX"],
            "all": available,
        }
        output_names = choices[args.backend]
        missing = set(output_names) - set(available)
        if missing:
            parser.error(f"Выходы {sorted(missing)} отсутствуют. Проверьте вариант Compose в README.")

        vectors = []
        for name in output_names:
            vector = request_embedding(client, image_input, name)
            print(name, vector.shape, vector[0, :8])
            vectors.append(vector)
        if len(vectors) == 2:
            compare_embeddings(*vectors)

        if args.profile:
            print(f"\n{'Выход Triton':22} {'Медиана, мс':>12} {'p95, мс':>10} {'Запросов/с':>12}")
            for name in output_names:
                median, p95, rate = measure(client, image_input, name)
                print(f"{name:22} {median:12.2f} {p95:10.2f} {rate:12.2f}")


if __name__ == "__main__":
    main()

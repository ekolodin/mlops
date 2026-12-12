"""Процесс macOS, исполняющий SigLIP 2 на Apple GPU по запросу Python-бэкенда Triton."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import platform
import traceback

import numpy as np


class MLXHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        """Сообщить готовность после загрузки модели и прогрева."""
        if self.path != "/health":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        """Принять FP32-пиксели в формате .npy и вернуть эмбеддинги в том же формате."""
        if self.path != "/infer":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            # Максимальный батч из конфига Triton плюс заголовок .npy.
            if not 0 < size <= 4 * 3 * 256 * 256 * 4 + 4096:
                raise ValueError("Допустим батч от одной до четырёх картинок")
            pixels = np.load(BytesIO(self.rfile.read(size)), allow_pickle=False)
            if not isinstance(pixels, np.ndarray):
                raise ValueError("Ожидается один массив .npy")
            if pixels.ndim != 4 or pixels.shape[1:] != (3, 256, 256):
                raise ValueError("Ожидается форма [batch, 3, 256, 256]")
            if not 1 <= pixels.shape[0] <= 4 or pixels.dtype != np.float32:
                raise ValueError("Ожидается FP32, batch от 1 до 4")
            if not np.isfinite(pixels).all():
                raise ValueError("В пикселях есть NaN или бесконечность")
        except (ValueError, EOFError) as error:
            self.send_error(400, "Invalid tensor", explain=str(error))
            return

        try:
            embedding = self.server.infer(pixels)
        except Exception:
            traceback.print_exc()
            self.send_error(500, "MLX inference failed")
            return
        payload = BytesIO()
        np.save(payload, embedding, allow_pickle=False)
        data = payload.getvalue()
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        """Отключить построчный HTTP-лог для серии замеров."""


def main():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Нужен нативный Python arm64 на Mac с Apple Silicon")

    import mlx.core as mx
    from mlx_embeddings import load

    mx.set_default_device(mx.gpu)
    model, _ = load("google/siglip2-base-patch32-256")
    model.eval()

    def infer(pixels):
        """Исполнить зрительный энкодер и дождаться результата на GPU."""
        features = model.get_image_features(pixel_values=mx.array(pixels))
        mx.eval(features)
        return np.asarray(features, dtype=np.float32)

    infer(np.zeros((1, 3, 256, 256), dtype=np.float32))
    # Один поток последовательно исполняет запросы к одному экземпляру модели.
    with HTTPServer(("127.0.0.1", 8503), MLXHandler) as server:
        server.infer = infer
        print("MLX готов на http://127.0.0.1:8503", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

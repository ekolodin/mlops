"""Тестовые изображения для sanity_check.py и check_preprocess.py (всё генерируется детерминированно)."""

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent


def _noise(width, height, mode="RGB", seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (height // 8 + 1, width // 8 + 1, 3), dtype=np.uint8)
    image = Image.fromarray(base).resize((width, height), Image.Resampling.BILINEAR)
    return image.convert(mode)


def _encode(image, fmt):
    out = BytesIO()
    image.save(out, format=fmt)
    return out.getvalue()


def png_with_broken_crc():
    data = bytearray(_encode(_noise(32, 32), "PNG"))
    idat = data.index(b"IDAT")
    length = int.from_bytes(data[idat - 4 : idat], "big")
    data[idat + 4 + length] ^= 0xFF
    return bytes(data)


def valid_images():
    """Имя -> байты файла: разные размеры, пропорции, форматы и цветовые режимы."""
    return {
        "cats.jpg (реальный JPEG)": (HERE / "inputs/cats.jpg").read_bytes(),
        "широкий 400x150 JPEG": _encode(_noise(400, 150, seed=1), "JPEG"),
        "высокий 150x400 JPEG": _encode(_noise(150, 400, seed=2), "JPEG"),
        "квадрат 64x64 PNG (апскейл)": _encode(_noise(64, 64, seed=3), "PNG"),
        "серый 300x200 PNG (режим L)": _encode(_noise(300, 200, "L", seed=4), "PNG"),
        "RGBA 220x330 PNG": _encode(_noise(220, 330, "RGBA", seed=5), "PNG"),
    }


def invalid_inputs():
    """Имя -> строка base64 (или произвольная строка), которую ансамбль обязан отклонить ошибкой."""
    good = (HERE / "inputs/cats.jpg").read_bytes()
    b64 = lambda raw: base64.b64encode(raw).decode()  # noqa: E731
    return {
        "не base64 ('%%%')": "%%%",
        "base64 не-ASCII ('я')": "яяяя",
        "base64 от текста, не картинка": b64(b"not an image"),
        "обрезанный JPEG": b64(good[: len(good) // 2]),
        "PNG с битой CRC": b64(png_with_broken_crc()),
    }

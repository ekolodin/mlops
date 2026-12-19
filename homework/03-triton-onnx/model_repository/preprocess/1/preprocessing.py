"""Timm-compatible JPEG preprocessing shared by Triton and local checks."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

INPUT_SIZE = 224
CROP_PCT = 0.875
RESIZE_SIZE = round(INPUT_SIZE / CROP_PCT)
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
INTERPOLATION = Image.Resampling.BICUBIC


def preprocess_pil(image: Image.Image) -> np.ndarray:
    """Convert one PIL image to contiguous float32 RGB NCHW tensor data."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Изображение должно иметь ненулевую ширину и высоту.")

    if width < height:
        resized_width = RESIZE_SIZE
        resized_height = int(RESIZE_SIZE * height / width)
    else:
        resized_height = RESIZE_SIZE
        resized_width = int(RESIZE_SIZE * width / height)

    image = image.resize((resized_width, resized_height), resample=INTERPOLATION)
    left = int(round((resized_width - INPUT_SIZE) / 2.0))
    top = int(round((resized_height - INPUT_SIZE) / 2.0))
    image = image.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))

    pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    pixels = np.transpose(pixels, (2, 0, 1))
    pixels = (pixels - MEAN) / STD
    pixels = np.ascontiguousarray(pixels, dtype=np.float32)
    if pixels.shape != (3, INPUT_SIZE, INPUT_SIZE):
        raise RuntimeError(f"Неверная форма предобработанного изображения: {pixels.shape}")
    if not np.isfinite(pixels).all():
        raise ValueError("Предобработанное изображение содержит NaN или бесконечность.")
    return pixels


def preprocess_image(encoded_image: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes and return [3, 224, 224] float32 pixels."""
    if not isinstance(encoded_image, (bytes, bytearray, memoryview)):
        raise TypeError("Вход должен содержать байты изображения.")
    if not encoded_image:
        raise ValueError("Получен пустой вход вместо изображения.")
    try:
        with Image.open(BytesIO(bytes(encoded_image))) as image:
            return preprocess_pil(image)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Не удалось прочитать изображение: {exc}") from exc


def preprocess_batch(encoded_images: list[bytes]) -> np.ndarray:
    """Return a batch with shape [B, 3, 224, 224]."""
    if not encoded_images:
        raise ValueError("Батч изображений не может быть пустым.")
    return np.stack([preprocess_image(image) for image in encoded_images], axis=0)

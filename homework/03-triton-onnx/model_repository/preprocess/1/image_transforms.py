"""Предобработка по pretrained_cfg модели: короткая сторона 256 (bicubic), центр 224, нормировка ImageNet."""

import base64
import binascii
from io import BytesIO

import numpy as np
from PIL import Image

INPUT_SIZE = 224
CROP_PCT = 0.875
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def decode_image(b64):
    """base64-строка с файлом JPEG/PNG → RGB-изображение; ValueError на неверный вход."""
    try:
        raw = base64.b64decode(b64, validate=True)
        with Image.open(BytesIO(raw)) as image:
            return image.convert("RGB")
    except (binascii.Error, OSError) as error:
        raise ValueError(f"invalid image: {error}") from error


def to_pixels(image):
    """Как eval-трансформ timm: resize, center crop, /255, (x - mean) / std → [3, 224, 224] float32."""
    scale = int(INPUT_SIZE / CROP_PCT)
    width, height = image.size
    if width <= height:
        size = (scale, int(scale * height / width))
    else:
        size = (int(scale * width / height), scale)
    image = image.resize(size, Image.BICUBIC)
    left = int(round((size[0] - INPUT_SIZE) / 2.0))
    top = int(round((size[1] - INPUT_SIZE) / 2.0))
    image = image.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))
    pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
    return (pixels - MEAN) / STD

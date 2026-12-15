"""Чистая функция предобработки (без Triton): её же использует sanity_check.py."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SHORT_SIDE = 256  # = 224 / crop_pct (0.875) из pretrained_cfg timm
CROP = 224


def prepare_image(encoded):
    """base64 JPEG/PNG -> float32 [1,3,224,224].

    Resize короткой стороны до 256 (bicubic, длинная сторона - int(256*длинная/короткая), как в torchvision.Resize),
    center crop 224, ImageNet-нормализация. Серые/RGBA/палитровые изображения приводятся к RGB.
    """
    raw = base64.b64decode(encoded, validate=True)
    with Image.open(BytesIO(raw)) as image:
        image.verify()  # проверяет структуру файла и CRC чанков PNG (при load() битая CRC не заметна)
    with Image.open(BytesIO(raw)) as image:
        image = image.convert("RGB")
    width, height = image.size
    if width <= height:
        size = (SHORT_SIDE, int(SHORT_SIDE * height / width))
    else:
        size = (int(SHORT_SIDE * width / height), SHORT_SIDE)
    image = image.resize(size, Image.Resampling.BICUBIC)
    left, top = int(round((image.width - CROP) / 2.0)), int(round((image.height - CROP) / 2.0))
    image = image.crop((left, top, left + CROP, top + CROP))
    pixels = (np.asarray(image, dtype=np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])

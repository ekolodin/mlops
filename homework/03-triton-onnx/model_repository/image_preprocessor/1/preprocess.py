import base64
from io import BytesIO

import numpy as np
from PIL import Image


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(encoded):
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True)), formats=["JPEG"]) as image:
        rgb = image.convert("RGB")

    width, height = rgb.size
    short_side = min(width, height)
    resized = rgb.resize(
        (256 * width // short_side, 256 * height // short_side),
        Image.Resampling.BICUBIC,
    )
    left = round((resized.width - 224) / 2)
    top = round((resized.height - 224) / 2)
    pixels = np.asarray(resized.crop((left, top, left + 224, top + 224)), dtype=np.float32)
    pixels = (pixels / np.float32(255.0) - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))

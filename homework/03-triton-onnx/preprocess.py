"""MobileNetV3 ImageNet evaluation transform, shared with the Triton backend."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(encoded):
    raw = base64.b64decode(encoded, validate=True)
    with Image.open(BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        width, height = rgb.size
        if width <= height:
            resized = (256, int(256 * height / width))
        else:
            resized = (int(256 * width / height), 256)
        rgb = rgb.resize(resized, Image.Resampling.BICUBIC)
        left = int(round((resized[0] - 224) / 2.0))
        top = int(round((resized[1] - 224) / 2.0))
        rgb = rgb.crop((left, top, left + 224, top + 224))
        pixels = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
    pixels = (pixels - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None, ...])

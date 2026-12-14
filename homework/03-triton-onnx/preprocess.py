import base64
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
SIZE = 224


def prepare_image_bytes(jpeg_bytes: bytes) -> np.ndarray:
    with Image.open(BytesIO(jpeg_bytes)) as image:
        rgb = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    x = np.asarray(rgb, dtype=np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None]
    return ((x - MEAN) / STD).astype(np.float32)


def prepare_image_path(path: Path) -> np.ndarray:
    return prepare_image_bytes(path.read_bytes())


def image_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")

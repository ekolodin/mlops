"""Независимая проверка предобработки: наша prepare_image против эталонных transforms из timm (pretrained_cfg модели)."""

import base64
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from io import BytesIO

from cases import valid_images

sys.path.insert(0, str(Path(__file__).parent / "model_repository/preprocess/1"))
from preprocessing import prepare_image  # noqa: E402

model = timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=False)
config = timm.data.resolve_data_config({}, model=model)
transform = timm.data.create_transform(**config)
print("timm config:", {k: config[k] for k in ("input_size", "interpolation", "crop_pct", "mean", "std")})
worst = 0.0
for name, raw in valid_images().items():
    reference = transform(Image.open(BytesIO(raw)).convert("RGB")).numpy()[None]
    ours = prepare_image(base64.b64encode(raw))
    error = float(np.abs(ours - reference).max())
    worst = max(worst, error)
    print(f"{name}: форма {ours.shape}, макс. абс. разница с timm {error:.2e}")
if worst > 1e-5:
    sys.exit(f"FAIL: разница с timm {worst:.2e}")
print("OK: предобработка совпадает с timm")

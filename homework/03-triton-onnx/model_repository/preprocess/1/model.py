import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        cfg = json.loads(Path(__file__).with_name("preprocess.json").read_text())
        _, self.height, self.width = cfg["input_size"]
        self.short_side = math.floor(self.height / cfg["crop_pct"])
        self.interpolation = Image.Resampling[cfg["interpolation"].upper()]
        self.mean = np.asarray(cfg["mean"], dtype=np.float32)
        self.std = np.asarray(cfg["std"], dtype=np.float32)

    def preprocess(self, encoded):
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as source:
            image = source.convert("RGB")
        w, h = image.size
        short = min(w, h)
        image = image.resize((w * self.short_side // short, h * self.short_side // short),
                             self.interpolation)
        left = round((image.width - self.width) / 2)
        top = round((image.height - self.height) / 2)
        image = image.crop((left, top, left + self.width, top + self.height))
        pixels = np.asarray(image, dtype=np.float32) / 255
        return ((pixels - self.mean) / self.std).transpose(2, 0, 1)

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                encoded = pb_utils.get_input_tensor_by_name(request, "JPEG_BASE64").as_numpy()
                batch = np.ascontiguousarray([self.preprocess(row[0]) for row in encoded])
                tensor = pb_utils.Tensor("PIXELS", batch)
                response = pb_utils.InferenceResponse(output_tensors=[tensor])
            except (ValueError, OSError) as exc:
                response = pb_utils.InferenceResponse(error=pb_utils.TritonError(str(exc)))
            responses.append(response)
        return responses

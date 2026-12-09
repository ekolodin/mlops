"""inputs.json для perf_analyzer: контрольный JPEG строкой base64, один объект в запросе."""

import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

image = base64.b64encode((HERE / "data/cats.jpg").read_bytes()).decode("ascii")
data = {"data": [{"IMAGE_B64": [image]}]}
(HERE / "inputs.json").write_text(json.dumps(data) + "\n")
print(f"inputs.json: строка base64 длиной {len(image)}")

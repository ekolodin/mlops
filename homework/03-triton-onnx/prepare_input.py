"""Encode the tracked JPEG in the JSON format consumed by perf_analyzer."""
import base64
import json
from pathlib import Path

root = Path(__file__).resolve().parent
encoded = base64.b64encode((root / "sample.jpg").read_bytes()).decode("ascii")
(root / "inputs.json").write_text(json.dumps({"data": [{"IMAGE_B64": [encoded]}]}) + "\n")

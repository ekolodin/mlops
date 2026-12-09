from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT / "model_repository"


def section(text: str, key: str) -> str:
    match = re.search(rf"\b{re.escape(key)}\s*:\s*\"([^\"]+)\"", text)
    if not match:
        raise AssertionError(f"Missing {key} in config.")
    return match.group(1)


class ModelRepositoryTests(unittest.TestCase):
    def test_all_three_models_and_versions_exist(self):
        for name in ("preprocess", "mobilenet_onnx", "image_embedding"):
            model_dir = REPOSITORY / name
            self.assertTrue((model_dir / "config.pbtxt").is_file())
            self.assertTrue((model_dir / "1").is_dir())

    def test_ensemble_maps_connect_the_two_models(self):
        ensemble = (REPOSITORY / "image_embedding" / "config.pbtxt").read_text(encoding="utf-8")
        self.assertEqual(section(ensemble, "platform"), "ensemble")
        self.assertIn('model_name: "preprocess"', ensemble)
        self.assertIn('model_name: "mobilenet_onnx"', ensemble)
        self.assertIn('key: "IMAGE_BYTES" value: "IMAGE_BYTES"', ensemble)
        self.assertIn('key: "PIXELS" value: "PIXELS"', ensemble)
        self.assertIn('key: "EMBEDDING" value: "EMBEDDING"', ensemble)
        self.assertIn('data_type: TYPE_STRING dims: [ 1 ]', ensemble)
        self.assertIn('data_type: TYPE_FP32 dims: [ 1024 ]', ensemble)

    def test_intermediate_tensor_contract_matches_preprocess_and_onnx(self):
        pre = (REPOSITORY / "preprocess" / "config.pbtxt").read_text(encoding="utf-8")
        onnx = (REPOSITORY / "mobilenet_onnx" / "config.pbtxt").read_text(encoding="utf-8")
        self.assertIn('name: "PIXELS" data_type: TYPE_FP32 dims: [ 3, 224, 224 ]', pre)
        self.assertIn('name: "PIXELS" data_type: TYPE_FP32 dims: [ 3, 224, 224 ]', onnx)
        self.assertIn('name: "EMBEDDING" data_type: TYPE_FP32 dims: [ 1024 ]', onnx)
        self.assertIn('platform: "onnxruntime_onnx"', onnx)
        self.assertIn('backend: "python"', pre)


if __name__ == "__main__":
    unittest.main()

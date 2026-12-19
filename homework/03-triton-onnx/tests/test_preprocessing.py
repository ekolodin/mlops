from __future__ import annotations

import sys
import unittest
import base64
import json
import struct
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PREPROCESS_DIR = ROOT / "model_repository" / "preprocess" / "1"
sys.path.insert(0, str(PREPROCESS_DIR))
sys.path.insert(0, str(ROOT))

from preprocessing import preprocess_batch, preprocess_image  # noqa: E402
from generate_fixture import create_fixture  # noqa: E402


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image_path = ROOT / "fixtures" / "sample.jpg"
        if not cls.image_path.exists():
            create_fixture(cls.image_path)
        cls.encoded = cls.image_path.read_bytes()

    def test_single_image_contract(self):
        actual = preprocess_image(self.encoded)
        self.assertEqual(actual.shape, (3, 224, 224))
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(actual.flags.c_contiguous)
        self.assertTrue(np.isfinite(actual).all())

    def test_batch_contract(self):
        actual = preprocess_batch([self.encoded, self.encoded])
        self.assertEqual(actual.shape, (2, 3, 224, 224))
        np.testing.assert_array_equal(actual[0], actual[1])

    def test_matches_timm_reference_transform(self):
        import torch

        torch.set_num_threads(1)
        import timm

        model = timm.create_model("mobilenetv3_small_100.lamb_in1k", pretrained=False)
        transform = timm.data.create_transform(
            **timm.data.resolve_model_data_config(model), is_training=False
        )
        with Image.open(BytesIO(self.encoded)) as image:
            reference = transform(image).numpy()
        actual = preprocess_image(self.encoded)
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-6)

    def test_rejects_empty_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            preprocess_image(b"")
        with self.assertRaises(ValueError):
            preprocess_image(b"not an image")
        with self.assertRaises(TypeError):
            preprocess_image("not bytes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            preprocess_batch([])

    def test_perf_analyzer_string_payload_is_length_prefixed(self):
        payload = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
        item = payload["data"][0]["IMAGE_BYTES"]
        encoded = base64.b64decode(item["content"]["b64"])
        byte_length = struct.unpack("<I", encoded[:4])[0]
        self.assertEqual(item["shape"], [1])
        self.assertEqual(byte_length, len(encoded) - 4)
        self.assertEqual(encoded[4:], self.encoded)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roofline import a10_roofline_bound, conv_cost  # noqa: E402


class RooflineTests(unittest.TestCase):
    def test_pointwise_conv_formula_and_batch_scaling(self):
        shapes = ((1, 16, 56, 56), (1, 72, 56, 56), (72, 16, 1, 1))
        one = conv_cost(*shapes, groups=1, batch_size=1)
        four = conv_cost(*shapes, groups=1, batch_size=4)
        self.assertEqual(one.macs, 56 * 56 * 72 * 16)
        self.assertEqual(one.flops, 2 * one.macs)
        self.assertEqual(four.flops, 4 * one.flops)
        self.assertGreater(four.arithmetic_intensity, one.arithmetic_intensity)

    def test_depthwise_channel_geometry(self):
        cost = conv_cost(
            (1, 48, 14, 14),
            (1, 48, 14, 14),
            (48, 1, 5, 5),
            groups=48,
            batch_size=4,
        )
        self.assertEqual(cost.macs, 4 * 14 * 14 * 48 * 25)
        self.assertLess(cost.arithmetic_intensity, 52)
        self.assertEqual(a10_roofline_bound(cost.arithmetic_intensity), "память")


if __name__ == "__main__":
    unittest.main()

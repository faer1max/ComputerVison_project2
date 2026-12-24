"""Unit tests for the fixed-grid readout definitions."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from readouts import local_2x2_score, tail_mean, top_fraction_on_448_map


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.arange(1024, dtype=np.float64).reshape(32, 32)

    def test_official_top1_uses_ten_patches(self):
        self.assertAlmostEqual(tail_mean(self.grid, 0.01),
                               float(np.mean(np.arange(1014, 1024))))

    def test_top03_uses_three_patches(self):
        self.assertAlmostEqual(tail_mean(self.grid, 0.003),
                               float(np.mean(np.arange(1021, 1024))))

    def test_squared_readout_uses_squared_tail_values(self):
        expected = float(np.mean(np.square(np.arange(1021, 1024))))
        self.assertAlmostEqual(tail_mean(self.grid, 0.003, power=2), expected)

    def test_map_readout_uses_ceil_count(self):
        # At the original 32x32 size with no smoothing, ceil makes the count four
        # rather than the floor count three used by the patch top-0.3% readout.
        expected = float(np.mean(np.arange(1020, 1024)))
        actual = top_fraction_on_448_map(self.grid, 0.003, power=1, size=32, sigma=0)
        self.assertAlmostEqual(actual, expected)

    def test_map_readout_squares_before_pooling(self):
        expected = float(np.mean(np.square(np.arange(1020, 1024))))
        actual = top_fraction_on_448_map(self.grid, 0.003, power=2, size=32, sigma=0)
        self.assertAlmostEqual(actual, expected)

    def test_local_2x2_rewards_a_contiguous_block(self):
        block = np.zeros((4, 4))
        block[1:3, 1:3] = 1.0
        self.assertEqual(local_2x2_score(block), 1.0)
        isolated = np.zeros((4, 4))
        isolated[1, 1] = 1.0
        self.assertEqual(local_2x2_score(isolated), 0.25)

    def test_local_2x2_differs_from_global_top_patch(self):
        block = np.zeros((32, 32))
        block[10, 10] = block[10, 11] = block[11, 10] = 1.0
        self.assertAlmostEqual(local_2x2_score(block), 0.75)
        self.assertAlmostEqual(tail_mean(block, 0.003), 1.0)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            tail_mean(np.ones((2, 2)) * np.nan, 0.01)
        with self.assertRaises(ValueError):
            local_2x2_score(np.ones((1, 4)))


if __name__ == "__main__":
    unittest.main()

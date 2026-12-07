"""Physical differences require paired actions and a fixed scale."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.physical_metrics import paired_transition_metrics


class PhysicalMetricsTests(unittest.TestCase):
    def test_pairing_and_normalization(self):
        nominal = np.array([[0., 0.], [1., 2.], [2., 4.]])
        shifted = np.array([[0., 0.], [2., 2.], [4., 4.]])
        actions = np.zeros((2, 1))
        result = paired_transition_metrics(nominal, shifted, actions, actions,
                                           {"position": np.array([2.])},
                                           {"position": slice(0, 1)})
        self.assertAlmostEqual(result["position"]["rms"], (2.5) ** 0.5)
        self.assertAlmostEqual(result["position"]["normalized_rms"], (2.5) ** 0.5 / 2)
        with self.assertRaises(ValueError):
            paired_transition_metrics(nominal, shifted, actions, np.ones((2, 1)),
                                      {"position": np.array([2.])},
                                      {"position": slice(0, 1)})


if __name__ == "__main__":
    unittest.main()

"""One and multi-step bank error use real successor positions."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.prediction_metrics import latent_horizon_mse


class Model:
    def encode(self, observation, task):
        return observation

    def next(self, latent, action, task):
        return latent + action


class PredictionTests(unittest.TestCase):
    def test_exact_and_accumulated_errors(self):
        observations = torch.tensor([[0.], [1.], [3.], [6.]])
        actions = torch.ones(3, 1)
        rows = latent_horizon_mse(Model(), observations, actions, [0], [1, 3])
        self.assertEqual(rows[0]["latent_mse"], 0)
        self.assertEqual(rows[1]["latent_mse"], 9)
        with self.assertRaises(ValueError):
            latent_horizon_mse(Model(), observations, actions, [2], [3])


if __name__ == "__main__":
    unittest.main()

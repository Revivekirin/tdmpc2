"""Numerical checks for read-only matched transition evaluation."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.cross_prediction_reward import evaluate_bank


class LinearModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.tensor(0.0))

    def encode(self, observation, task):
        return observation

    def next(self, latent, action, task):
        return latent + action + self.dummy * 0

    def reward(self, latent, action, task):
        return latent + action + self.dummy * 0


class CrossPredictionRewardTests(unittest.TestCase):
    def test_exact_h1_h3_and_immediate_reward(self):
        model = LinearModel().eval()
        bank = dict(observations=np.arange(5, dtype=np.float32).reshape(-1, 1),
                    actions=np.ones((4, 1), dtype=np.float32),
                    rewards=np.arange(1, 5, dtype=np.float32))
        before = model.dummy.detach().clone()
        actual = evaluate_bank(model, SimpleNamespace(num_bins=0), bank, batch_size=2)
        self.assertEqual(actual["h1_transitions"], 4)
        self.assertEqual(actual["h3_windows"], 2)
        for name in ("h1_mse", "h3_mse", "reward_mae", "reward_mse", "reward_bias"):
            self.assertEqual(actual[name], 0.0)
        self.assertTrue(torch.equal(model.dummy, before))
        self.assertIsNone(model.dummy.grad)

    def test_reward_errors_and_horizon_three_accumulation(self):
        model = LinearModel().eval()
        bank = dict(observations=np.array([[0], [1], [2], [5]], dtype=np.float32),
                    actions=np.ones((3, 1), dtype=np.float32),
                    rewards=np.array([0, 0, 0], dtype=np.float32))
        actual = evaluate_bank(model, SimpleNamespace(num_bins=0), bank, batch_size=2)
        self.assertAlmostEqual(actual["h1_mse"], 4 / 3)
        self.assertAlmostEqual(actual["h3_mse"], 4)
        self.assertAlmostEqual(actual["reward_mae"], 2)
        self.assertAlmostEqual(actual["reward_mse"], 14 / 3)
        self.assertAlmostEqual(actual["reward_bias"], 2)

    def test_rejects_misaligned_reward_labels(self):
        bank = dict(observations=np.zeros((4, 1), dtype=np.float32),
                    actions=np.zeros((3, 1), dtype=np.float32),
                    rewards=np.zeros(2, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            evaluate_bank(LinearModel(), SimpleNamespace(num_bins=0), bank)


if __name__ == "__main__":
    unittest.main()

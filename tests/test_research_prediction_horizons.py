"""Autoregressive prediction must use generated latents and valid bank windows."""

from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/nsgym/scripts"))
from evaluate_objective_matrix_prediction import prediction_mse


class LinearModel:
    def encode(self, observation, _task):
        return observation

    def next(self, latent, action, _task):
        return latent + 2 * action


@pytest.mark.parametrize("steps", [5, 50, 1000])
def test_autoregressive_horizons_use_generated_latents_and_valid_windows(steps):
    observations = np.arange(steps + 1, dtype=np.float32)[:, None]
    actions = np.ones((steps, 1), dtype=np.float32)
    result = prediction_mse(LinearModel(), observations, actions, torch.device("cpu"), batch_size=2)
    assert result == {1: 1.0, 2: 4.0, 3: 9.0}


def test_prediction_rejects_sequence_shorter_than_horizon():
    observations = np.zeros((3, 1), dtype=np.float32)
    actions = np.zeros((2, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="shorter"):
        prediction_mse(LinearModel(), observations, actions, torch.device("cpu"))

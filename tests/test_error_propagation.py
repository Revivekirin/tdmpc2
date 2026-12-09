"""Teacher forcing, rollout errors, and sampled latent sensitivity."""

from pathlib import Path
import hashlib
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.error_propagation import (
    propagation_rows, sampled_jacobian_spectral_norm)
from research.dynamics_shift.checkpoint_control_runner import error_propagation_job


class LinearDynamics:
    def next(self, latent, action, task):
        return 2 * latent + action


class ErrorPropagationTests(unittest.TestCase):
    def test_job_keeps_model_state_and_records_bound_provenance(self):
        class Model(torch.nn.Module):
            def encode(self, observation, task):
                return observation

            def next(self, latent, action, task):
                return 2 * latent + action

        with TemporaryDirectory() as directory:
            bank = Path(directory) / "bank"
            bank.mkdir()
            source = bank / "trajectory.npz"
            np.savez(source, observations=np.zeros((21, 1), dtype="f4"),
                     actions=np.ones((20, 1), dtype="f4"))
            class Agent:
                device = torch.device("cpu")
                model = Model()
            job = dict(job_id="job", checkpoint_id="model", checkpoint_path="model.pt",
                       bank_dir=str(bank), bank_file=source.name,
                       bank_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                       bank_seed=7, bank_condition=dict(schedule="nominal"))
            with patch("research.dynamics_shift.checkpoint_control_runner.load_agent",
                       return_value=Agent()):
                result = error_propagation_job(job, Path(directory),
                                               start_stride=100, jacobian_iterations=3)
            self.assertEqual(len(result["rows"]), 20)
            self.assertAlmostEqual(result["sampled_k_max"], 2.0, places=5)
            self.assertFalse(result["sampled_jacobian_is_global_bound"])
            self.assertEqual(len(result["jacobian"]), 1)

    def test_teacher_forcing_and_autoregressive_error_are_distinct(self):
        model = LinearDynamics()
        actual = torch.zeros(4, 1)
        actions = torch.ones(3, 1)
        rows = propagation_rows(model, actual, actions, [0], max_horizon=3)
        self.assertEqual([row["teacher_forced_l2"] for row in rows], [1., 1., 1.])
        self.assertEqual([row["rollout_error_l2"] for row in rows], [1., 3., 7.])
        self.assertEqual([row["empirical_secant_gain"] for row in rows], [None, 2., 2.])
        self.assertTrue(all(row["triangle_slack"] >= -1e-6 for row in rows))

    def test_sampled_jacobian_norm_of_linear_map(self):
        norm = sampled_jacobian_spectral_norm(
            LinearDynamics(), torch.zeros(1, 1), torch.ones(1, 1),
            iterations=3, seed=7)
        self.assertAlmostEqual(norm, 2.0, places=5)


if __name__ == "__main__":
    unittest.main()

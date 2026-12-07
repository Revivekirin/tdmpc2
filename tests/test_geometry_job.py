"""Small end-to-end fixed-bank geometry job with a model fixture."""

import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.checkpoint_control_runner import geometry_job


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._dynamics = torch.nn.Linear(3, 2)

    def encode(self, observation, task):
        return observation

    def next(self, latent, action, task):
        return self._dynamics(torch.cat((latent, action), dim=-1))


class GeometryJobTests(unittest.TestCase):
    def test_fixed_bank_result_and_restoration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            nominal = root / "nominal"
            nominal.mkdir()
            model = TinyModel()
            state_before = {key: value.detach().clone() for key, value in model.state_dict().items()}
            torch.save(dict(model=model.state_dict()), nominal / "model.pt")
            bank = root / "bank"
            bank.mkdir()
            source = bank / "trajectory.npz"
            np.savez(source, observations=np.array([[0., 0.], [1., 0.], [1., 1.]], dtype="f4"),
                     actions=np.array([[0.], [1.]], dtype="f4"))
            job = dict(job_id="geometry", checkpoint_id="tiny", checkpoint_path=str(nominal / "model.pt"),
                       bank_dir=str(bank), bank_file=source.name,
                       bank_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                       evaluation_seed=7, environment=dict(mode="nominal"))
            class Agent:
                device = torch.device("cpu")
            agent = Agent()
            agent.model = model
            with patch("research.dynamics_shift.checkpoint_control_runner.load_agent", return_value=agent):
                result = geometry_job(job, nominal, radii=[0.0, 0.01], directions=2,
                                      lanczos_iterations=2)
            self.assertEqual(result["restoration_status"], "PASS")
            self.assertEqual(len(result["metrics"]), 2)
            self.assertGreaterEqual(result["metrics"][1]["first_order_sharpness_estimate"], 0)
            for key, value in state_before.items():
                torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

"""CPU numerical checks for the disposable milestone-displacement analysis."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

SOURCE = Path(__file__).with_name("exploratory_update_geometry.py")
spec = importlib.util.spec_from_file_location("exploratory_update_geometry", SOURCE)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
sys.path.insert(0, str(SOURCE.parents[1] / "tdmpc2"))


class LinearPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._dynamics = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        self._dynamics.weight.data.fill_(2.0)

    def encode(self, observation, task):
        return observation

    def next(self, latent, action, task):
        return self._dynamics(latent) + action


class ExploratoryGeometryTests(unittest.TestCase):
    def test_weighted_gradient_hvp_and_finite_difference(self):
        model = LinearPredictor().eval()
        observations = np.arange(1, 6, dtype=np.float64).reshape(-1, 1)
        actions = np.zeros((4, 1), dtype=np.float64)
        banks = {"bank": dict(observations=observations, actions=actions)}
        records = [dict(sha256="bank")]
        parts = experiment.chunks(model, records, banks, torch.device("cpu"), 3)
        params = list(model._dynamics.parameters())
        x = torch.tensor([1., 2., 3., 4.], dtype=torch.float64)
        target = x + 1
        expected_loss = ((2*x-target)**2).mean()
        expected_grad = (2*(2*x-target)*x).mean()
        expected_hessian = (2*x.square()).mean()
        self.assertAlmostEqual(experiment.score(model, parts), float(expected_loss))
        torch.testing.assert_close(experiment.derivative(model, params, parts), expected_grad.reshape(1))
        vector = torch.tensor([0.25], dtype=torch.float64)
        torch.testing.assert_close(experiment.derivative(model, params, parts, vector=vector),
                                   (expected_hessian*vector).reshape(1))
        before = params[0].detach().clone()
        self.assertLess(experiment.hvp_check(model, params, parts[0], vector), 1e-8)
        torch.testing.assert_close(params[0].detach(), before, rtol=0, atol=0)

    def test_actual_interval_inventory_and_no_fabricated_adam_pair(self):
        snapshots, banks, pairs, info = experiment.audit_sources()
        self.assertEqual((len(snapshots), len(banks), len(pairs)), (144, 80, 66))
        self.assertEqual(info["available_snapshots"], 90)
        self.assertEqual(sum(p["selected_curvature"] for p in pairs), 6)
        self.assertEqual(sum(p["method"] == "DQ-Adam" for p in pairs), 0)
        d_adam = [p for p in pairs if p["method"] == "D-Adam"]
        self.assertEqual(len(d_adam), 6)
        self.assertTrue(all((p["from_transition"], p["to_transition"]) == (0, 3000)
                            for p in d_adam))
        self.assertTrue(all(p["missing_requested_inside"] == "300,750,1500,2250"
                            for p in d_adam))


if __name__ == "__main__":
    unittest.main()

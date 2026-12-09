"""Correctness gates for the temporary physical/parameter probe."""

import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tdmpc2")]

from bound_analysis import bound_values


class BoundTest(unittest.TestCase):
    def test_exact_and_direct_triangle(self):
        row = bound_values(base_loss=1.0, physical_loss=4.0, virtual_loss=1.0,
                           kappa=1.0, physical_norm=1.0, radius=0.1,
                           s0_estimate=0.0, s1_estimate=0.0)
        self.assertEqual(row["exact_triangle_bound"], 4.0)
        self.assertEqual(row["direct_physical_bound"], 4.0)

    def test_exact_violation_rejected(self):
        with self.assertRaises(AssertionError):
            bound_values(base_loss=1.0, physical_loss=9.0, virtual_loss=1.0,
                         kappa=1.0, physical_norm=3.0, radius=0.1,
                         s0_estimate=0.0, s1_estimate=0.0)

    def test_empirical_s1_can_violate(self):
        row = bound_values(base_loss=1.0, physical_loss=9.0, virtual_loss=4.0,
                           kappa=1.0, physical_norm=2.0, radius=0.1,
                           s0_estimate=3.0, s1_estimate=0.0)
        self.assertTrue(row["s1_estimate_violation"])


class TorchProbeTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is required on the evaluation server")
        self.torch = torch

    def test_radius_and_model_restoration(self):
        from parameter_probe import (make_response, metrics, optimize_linear,
                                     optimize_nonlinear)
        torch = self.torch
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cfg = type("Cfg", (), {"multitask": False})()
                self._dynamics = torch.nn.Linear(3, 2)

            def encode(self, observations, task):
                return observations
        class Agent:
            device = "cpu"
            model = Model()
        agent = Agent()
        before = {key: value.detach().clone() for key, value in agent.model.state_dict().items()}
        response, zero = make_response(agent, [[0.2, 0.1], [0.4, 0.3]], [[0.5], [0.6]])
        b = torch.full((2, 2), 0.05)
        radius = 0.01
        linear, linear_response, _ = optimize_linear(response, zero, b, radius=radius, iterations=3, lr=0.01)
        nonlinear, _ = optimize_nonlinear(response, zero, b, radius=radius, iterations=3, lr=0.01)
        self.assertLessEqual(float(linear.norm()), radius + 1e-6)
        self.assertLessEqual(float(nonlinear.norm()), radius + 1e-6)
        self.assertLess(float((response(linear)-response(zero)-linear_response).abs().max()), 1e-6)
        self.assertAlmostEqual(metrics(response, response, zero, zero, b, b)["fit_coverage"], 0.0)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in agent.model.state_dict().items()))


@unittest.skipUnless(os.environ.get("PPE_SIM_TEST") == "1", "set PPE_SIM_TEST=1 on server")
class SimulatorPairTest(unittest.TestCase):
    def test_same_state_same_parameter_and_no_leakage(self):
        from physical_pairs import assert_no_leakage, collect, save, load
        import tempfile
        rows = collect(fit_count=2, test_count=2, magnitudes=(0.01,), seed=990_000)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.npz"
            save(path, rows)
            data = load(path)
            self.assertEqual(len(assert_no_leakage(data)), 10)
            self.assertEqual(len(data["eta"]), 10 * 3 * 4)


if __name__ == "__main__":
    unittest.main()

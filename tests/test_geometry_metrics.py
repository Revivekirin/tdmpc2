"""Analytical checks for the generic geometry primitives."""

import pathlib
import sys
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.geometry_metrics import (
    first_order_sharpness, gradient, hvp, lanczos_extremes,
    temporary_perturbation, zeroth_order_sharpness,
)


class GeometryMetricsTests(unittest.TestCase):
    def test_quadratic_gradient_hessian_and_sign(self):
        point = torch.nn.Parameter(torch.tensor([2.0, 1.0], dtype=torch.float64))
        diagonal = torch.tensor([3.0, -5.0], dtype=torch.float64)
        loss = lambda: 0.5 * (diagonal * point.square()).sum()
        torch.testing.assert_close(gradient(loss, [point]), torch.tensor([6.0, -5.0], dtype=torch.float64))
        torch.testing.assert_close(hvp(loss, [point], torch.ones(2, dtype=torch.float64)), diagonal)
        extremes = lanczos_extremes(loss, [point], iterations=2)
        self.assertAlmostEqual(extremes["maximum_positive_eigenvalue"], 3.0, places=5)
        self.assertAlmostEqual(extremes["largest_magnitude_eigenvalue"], -5.0, places=5)
        sharpness = first_order_sharpness(loss, [point], 0.1, directions=8)
        self.assertAlmostEqual(sharpness["baseline_gradient_norm_squared"], 61.0, places=5)
        self.assertGreaterEqual(sharpness["max_gradient_norm_squared"], 61.0)
        self.assertEqual(sharpness["searched_directions"], 8)

    def test_restoration_after_exception_and_random_sharpness(self):
        point = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
        before = point.detach().clone()
        with self.assertRaises(RuntimeError):
            with temporary_perturbation([point], torch.tensor([0.1, 0.2], dtype=torch.float64)):
                raise RuntimeError("interrupted")
        torch.testing.assert_close(point.detach(), before, rtol=0, atol=0)
        result = zeroth_order_sharpness(lambda: point.square().sum(), [point], 0.1, directions=4)
        self.assertEqual(result["radius"], 0.1)
        torch.testing.assert_close(point.detach(), before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

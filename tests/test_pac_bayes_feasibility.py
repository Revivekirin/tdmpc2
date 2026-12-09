"""Correctness checks for Final-A Gaussian feasibility and saved dynamics scope."""

import math
import unittest

import torch

from research.dynamics_shift import pac_bayes_feasibility as core


class GaussianFeasibilityTests(unittest.TestCase):
    def test_two_dimensional_tail_and_kl(self):
        # χ² with two degrees of freedom has exact survival exp(-x/2).
        result = core.feasibility(2.0, p=2, rho=1.0, sigma=0.5, n=100, delta=0.05)
        self.assertAlmostEqual(result["kl"], 8.0)
        self.assertAlmostEqual(result["tail_probability"], math.exp(-2.0), places=12)
        expected = math.sqrt((8 + math.log(400)) / 200) + math.exp(-2)
        self.assertAlmostEqual(result["feasibility_penalty"], expected, places=12)

    def test_identical_parent_and_posterior(self):
        result = core.feasibility(0.0, p=2, rho=1.0, sigma=0.5, n=100)
        self.assertEqual(result["kl"], 0.0)
        self.assertGreater(result["tail_probability"], 0)

    def test_only_dynamics_parameters_are_counted(self):
        prior = {"0.weight": torch.tensor([1.0, 2.0]), "0.bias": torch.tensor([3.0])}
        payload = {"model": {"_dynamics.0.weight": torch.tensor([2.0, 4.0]),
                             "_dynamics.0.bias": torch.tensor([3.0]),
                             "_Qs.0.weight": torch.tensor([999.0])}}
        state = core.dynamics_state(payload, prior)
        self.assertEqual(set(state), set(prior))
        self.assertAlmostEqual(core.displacement(prior, state), math.sqrt(5))
        adapter = {"adapter": {"predictor": state}}
        self.assertEqual(core.dynamics_state(adapter, prior), state)

    def test_best_setting_gate_uses_penalty_not_positive_kl(self):
        rows = [{"method": "D1-Adam", "radius": 1e-3, "hypothetical_iid_n": 100,
                 "min_feasibility_penalty": 0.9},
                {"method": "D1-Adam", "radius": 1e-3, "hypothetical_iid_n": 100,
                 "min_feasibility_penalty": 1.1}]
        summary = core.summarize([], rows)
        self.assertEqual(summary[0]["nonvacuous_count"], 1)

    def test_global_sigma_gate_covers_both_tail_regions(self):
        example = [{"run_id": "synthetic", "method": "D1-Adam",
                    "training_condition": "synthetic", "adaptation_seed": 1,
                    "displacement_l2": 2.0, "dynamics_dimension": 2}]
        row = core.global_sigma_gate(example, radii=(0.01,), n_values=(100,))[0]
        self.assertGreater(row["tail_threshold"], 0)
        self.assertGreater(row["lower_complexity_if_tail_below_threshold"], 1)
        self.assertTrue(row["all_sigma_vacuous_certified"])


if __name__ == "__main__":
    unittest.main()

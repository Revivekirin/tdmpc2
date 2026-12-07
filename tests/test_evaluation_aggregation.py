"""Irregular budgets and nested seed accounting."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.evaluation_aggregation import (
    factorial_contrast, irregular_auc, matched_budget_auc,
    paired_method_differences, summarize_control, summarize_prediction,
    time_to_recovery,
)


class AggregationTests(unittest.TestCase):
    def test_irregular_auc(self):
        self.assertEqual(irregular_auc([(300, 2), (0, 0), (100, 1)]), 350)
        with self.assertRaises(ValueError):
            irregular_auc([(0, 1), (0, 2)])
        matched = matched_budget_auc([(0, 0), (100, 1), (300, 2)],
                                     [(0, 0), (200, 10), (300, 4)])
        self.assertEqual(matched["matched_budget_count"], 2)
        self.assertEqual(matched["first_auc"], 300)
        self.assertEqual(matched["second_auc"], 600)
        self.assertEqual(time_to_recovery([(0, 1), (300, 2)], 3)["censored"], True)
        self.assertEqual(time_to_recovery([(0, 1), (300, 2)], 2)["recovery_budget"], 300)

    def test_missing_factorial_cell_not_imputed(self):
        self.assertEqual(factorial_contrast({(False, False): 1})["status"], "MISSING")
        complete = {(False, False): 0, (True, False): 1,
                    (False, True): 2, (True, True): 5}
        self.assertEqual(factorial_contrast(complete)["interaction"], 2)

    def test_seed_hierarchy_and_exact_pairing(self):
        base = dict(comparison_group="fixture", shift_parameter="mass",
                    shift_value=1.5, environment_steps=300,
                    evaluation_environment="fixed")
        records = [
            dict(base, method="D", adaptation_seed=1, evaluation_seed=10, episode_return=1),
            dict(base, method="D", adaptation_seed=1, evaluation_seed=11, episode_return=3),
            dict(base, method="D", adaptation_seed=2, evaluation_seed=10, episode_return=5),
            dict(base, method="Q", adaptation_seed=1, evaluation_seed=10, episode_return=4),
        ]
        summary = summarize_control(records)
        d = next(row for row in summary if row["method"] == "D")
        self.assertEqual(d["adaptation_seed_count"], 2)
        self.assertEqual(d["evaluation_episode_count"], 3)
        self.assertEqual(d["mean_return"], 3.5)
        paired = paired_method_differences(records, "D", "Q")
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]["second_minus_first"], 3)

    def test_prediction_seed_hierarchy(self):
        base = dict(comparison_group="fixture", method="D",
                    shift_parameter="mass", shift_value=1.5,
                    environment_steps=300, bank_condition="nominal", horizon=3)
        rows = [dict(base, adaptation_seed=1, latent_mse=value) for value in (1, 3)]
        rows.append(dict(base, adaptation_seed=2, latent_mse=5))
        summary = summarize_prediction(rows)[0]
        self.assertEqual(summary["adaptation_seed_count"], 2)
        self.assertEqual(summary["mean_latent_mse"], 3.5)

    def test_fixed_replay_optimizer_milestones_remain_distinct(self):
        base = dict(comparison_group="fixed-replay", method="D1-Adam",
                    shift_parameter="torso_mass", shift_value=1.5,
                    adaptation_seed=1, environment_steps=3000,
                    evaluation_environment="fixed", evaluation_seed=10)
        control = [dict(base, optimizer_steps=step, episode_return=value)
                   for step, value in ((118, 100), (294, 200))]
        self.assertEqual(len(summarize_control(control)), 2)
        prediction = [dict(base, optimizer_steps=step, bank_condition="fixed",
                           horizon=3, latent_mse=value)
                      for step, value in ((118, 0.2), (294, 0.1))]
        self.assertEqual(len(summarize_prediction(prediction)), 2)


if __name__ == "__main__":
    unittest.main()

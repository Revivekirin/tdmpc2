"""Ranking diagnostics handle constant scores and candidate-set regret."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.planning_metrics import candidate_ranking_metrics


class PlanningMetricsTests(unittest.TestCase):
    def test_reversal_and_constant_scores(self):
        reversed_result = candidate_ranking_metrics([1, 2, 3], [3, 2, 1], top_k=1)
        self.assertAlmostEqual(reversed_result["spearman"], -1)
        self.assertEqual(reversed_result["candidate_set_regret"], 2)
        self.assertFalse(reversed_result["best_candidate_agreement"])
        constant = candidate_ranking_metrics([1, 1, 1], [3, 2, 1])
        self.assertIsNone(constant["spearman"])
        self.assertIsNone(constant["kendall_tau_b"])


if __name__ == "__main__":
    unittest.main()

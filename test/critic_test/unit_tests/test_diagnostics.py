import math
import csv
import tempfile
import unittest
from pathlib import Path

from test.critic_test.common.metrics import calibration, candidate_ranking, shift_recovery
from test.critic_test.common.reference_returns import finite_return, mc_summary
from test.critic_test.analyze import _rows


class DiagnosticTests(unittest.TestCase):
    def test_calibration_bias_decomposition(self):
        result = calibration([2, 3, 4], [1, 2, 3])
        self.assertEqual(result["mae"], 1)
        self.assertEqual(result["centered_mae"], 0)
        self.assertEqual(result["bias_mse_fraction"], 1)
        self.assertEqual(result["spearman"], 1)

    def test_two_points_do_not_report_perfect_correlation(self):
        result = calibration([1, 2], [2, 3])
        self.assertIsNone(result["pearson"])
        self.assertIsNone(result["spearman"])
        self.assertIsNone(result["calibration_slope"])

    def test_recovery_undefined_when_shift_does_not_add_error(self):
        self.assertIsNone(shift_recovery(5, 4, 3)["recovery_fraction"])
        self.assertEqual(shift_recovery(1, 3, 2)["recovery_fraction"], 0.5)

    def test_finite_return_terminal_and_bootstrap(self):
        self.assertEqual(finite_return([1, 2], .5, bootstrap=4), 3)
        self.assertEqual(finite_return([1, 2], .5, terminated=[False, True], bootstrap=4), 2)

    def test_reference_uncertainty(self):
        self.assertIsNone(mc_summary([3])["mc_standard_error"])
        self.assertTrue(math.isclose(mc_summary([2, 4])["mc_standard_error"], 1))

    def test_candidate_set_centering(self):
        result = candidate_ranking([101, 102, 0, 1], [1, 2, 10, 11], ["a", "a", "b", "b"])
        self.assertEqual(result["candidate_centered_mae"], 0)

    def test_offline_input_requires_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"pairs.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["q_online", "q_reference"])
                writer.writeheader()
                writer.writerow({"q_online": 1, "q_reference": 1})
            with self.assertRaisesRegex(ValueError, "Missing measured fields"):
                _rows(path)


if __name__ == "__main__":
    unittest.main()

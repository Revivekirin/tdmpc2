"""Q error names retain continuation-policy semantics."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.value_metrics import q_calibration


class ValueMetricsTests(unittest.TestCase):
    def test_matched_and_mpc_discrepancy_are_named_separately(self):
        result = q_calibration([2, 4], [1, 5], matched_continuation_policy=True)
        self.assertEqual(result["metric_family"], "matched_policy_q_error")
        self.assertEqual(result["mae"], 1)
        self.assertEqual(result["signed_bias"], 0)
        mpc = q_calibration([2, 4], [1, 5], matched_continuation_policy=False)
        self.assertEqual(mpc["metric_family"], "mpc_return_discrepancy")


if __name__ == "__main__":
    unittest.main()

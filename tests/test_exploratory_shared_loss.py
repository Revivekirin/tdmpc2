"""Focused standard-library checks for the disposable loss-trajectory analysis."""

import importlib.util
from pathlib import Path
import unittest


SOURCE = Path(__file__).with_name("exploratory_shared_loss.py")
spec = importlib.util.spec_from_file_location("exploratory_shared_loss", SOURCE)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class SharedLossAnalysisTests(unittest.TestCase):
    def test_observed_pareto_and_ties(self):
        points = [dict(nominal_mse=1.0, shifted_mse=4.0),
                  dict(nominal_mse=2.0, shifted_mse=2.0),
                  dict(nominal_mse=4.0, shifted_mse=1.0),
                  dict(nominal_mse=3.0, shifted_mse=3.0),
                  dict(nominal_mse=2.0, shifted_mse=2.0)]
        self.assertEqual(analysis.pareto_flags(points), [True, True, True, False, True])

    def test_prespecified_thresholds_and_milestones(self):
        self.assertEqual(analysis.MILESTONES, (0, 300, 750, 1500, 2250, 3000))
        self.assertEqual((analysis.NOMINAL_FACTOR, analysis.SHIFTED_FACTOR), (1.25, 0.5))
        self.assertEqual(len(analysis.EVAL_SEEDS), 20)

    def test_snapshot_source_mapping(self):
        d = analysis.snapshot_dir("bthigh_damping", "D-Adam", 42000001)
        sam = analysis.snapshot_dir("torso_mass", "DQ-SAM", 42000003)
        self.assertIn("dynamics-only-750k-v1/runs/fixed-decision", str(d))
        self.assertIn("online-sam-grid12-v1/dq-sam", str(sam))
        self.assertNotEqual(d, sam)


if __name__ == "__main__":
    unittest.main()

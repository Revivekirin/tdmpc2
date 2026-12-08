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

    def test_findings_matches_csv_string_seed_to_integer_seed(self):
        rows = []
        for family in analysis.FAMILIES:
            for horizon in analysis.HORIZONS:
                for method in analysis.METHODS:
                    for seed in analysis.SEEDS:
                        rows.append(dict(family=family, horizon=horizon, method=method,
                                         adaptation_seed=str(seed), milestone=3000,
                                         nominal_mse=1.0, shifted_mse=2.0,
                                         acceptable=0, region_distance=(0.5 if "SAM" in method else 1.0)))
        report = analysis.findings(rows, dict(status="PARTIAL", available_snapshots=90))
        self.assertIn("D-SAM closer than D-Adam at matched t=3000: 3/3", report)
        self.assertIn("DQ-SAM closer than DQ-Adam at matched t=3000: 3/3", report)


if __name__ == "__main__":
    unittest.main()

"""Plotting uses only actual inventory counts."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.coverage_plot import render_coverage, render_control_summary


class CoveragePlotTests(unittest.TestCase):
    def test_empty_and_single_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            render_coverage([], root / "empty")
            self.assertIn("No checkpoints", (root / "empty/checkpoint_coverage.svg").read_text())
            render_coverage([dict(method="dynamics_q", environment_steps=300)], root / "single")
            svg = (root / "single/checkpoint_coverage.svg").read_text()
            self.assertIn("dynamics_q", svg)
            self.assertIn("300", svg)
            self.assertNotIn("frozen", svg)
            self.assertTrue((root / "single/coverage_source.csv").is_file())
            point = dict(method="dynamics_q", environment_steps=300, mean_return=-4.0,
                         evaluation_environment="fixed mass 1.5", adaptation_seed_count=2)
            figures = render_control_summary([point], root / "single")
            self.assertEqual(len(figures), 1)
            self.assertIn("Measured control return", figures[0].read_text())
            self.assertNotIn("<polyline", figures[0].read_text())
            second = dict(point, environment_steps=750, mean_return=-2.0)
            lines = render_control_summary([point, second], root / "single",
                                           stem_prefix="trajectory-")
            self.assertIn("<polyline", lines[0].read_text())
            mse = dict(point, mean_return=0.0008, dynamics_optimizer_steps=8)
            figure = render_control_summary([mse], root / "single", stem_prefix="mse-",
                                            y_min_zero=True,
                                            x_field="dynamics_optimizer_steps",
                                            x_label="Dynamics optimizer steps")[0].read_text()
            self.assertIn("Dynamics optimizer steps", figure)
            self.assertNotIn(">-0.", figure)


if __name__ == "__main__":
    unittest.main()

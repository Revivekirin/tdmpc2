"""Prediction seed selection preserves the original held-out split."""

from pathlib import Path
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments/nsgym/scripts"
sys.path.insert(0, str(SCRIPTS))

from evaluate_objective_matrix_prediction_selected import selected_seeds


class PredictionSeedSelectionTest(unittest.TestCase):
    def test_prefix_and_full_selection(self):
        config = {"evaluation_seeds": [54000001, 54000002, 54000003]}
        self.assertEqual(selected_seeds(config, 2), [54000001, 54000002])
        self.assertEqual(selected_seeds(config, 3), config["evaluation_seeds"])

    def test_rejects_out_of_range_and_duplicate_seeds(self):
        config = {"evaluation_seeds": [1, 2, 3]}
        for count in (0, 4, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                selected_seeds(config, count)
        with self.assertRaises(ValueError):
            selected_seeds({"evaluation_seeds": [1, 1]}, 1)


if __name__ == "__main__":
    unittest.main()

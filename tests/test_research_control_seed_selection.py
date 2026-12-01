"""Selected control seeds must stay within the original held-out protocol."""

from pathlib import Path
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments/nsgym/scripts"
sys.path.insert(0, str(SCRIPTS))

from evaluate_objective_matrix_control import selected_seeds


class ControlSeedSelectionTest(unittest.TestCase):
    def test_prefix_and_default_preserve_official_seed_order(self):
        config = {"evaluation_seeds": [43000001, 43000002, 43000003]}
        self.assertEqual(selected_seeds(config, 2), [43000001, 43000002])
        self.assertEqual(selected_seeds(config, None), config["evaluation_seeds"])
        self.assertEqual(config["evaluation_seeds"], [43000001, 43000002, 43000003])

    def test_rejects_invalid_or_repeated_seed_selection(self):
        config = {"evaluation_seeds": [1, 2, 3]}
        for count in (0, 4, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                selected_seeds(config, count)
        with self.assertRaises(ValueError):
            selected_seeds({"evaluation_seeds": [1, 1]}, 1)


if __name__ == "__main__":
    unittest.main()

"""Input provenance and aggregation checks for the full 0→3000 Taylor test."""

import hashlib
from pathlib import Path
import sys
import unittest

import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS.parent / "tdmpc2"))
import exploratory_full_interval_taylor as experiment
from research.dynamics_shift.checkpoint_load import resolved_model_state


class FullIntervalTaylorTests(unittest.TestCase):
    def test_full_grid_and_verifiable_nominal_initialization(self):
        pairs, banks, info = experiment.source_inventory()
        self.assertEqual((len(pairs), len(banks)), (24, 80))
        self.assertEqual({r["method"] for r in pairs}, set(experiment.METHODS))
        self.assertEqual({(r["from_transition"], r["to_transition"]) for r in pairs}, {(0, 3000)})
        self.assertEqual(sum(bool(r["saved_step0_path"]) for r in pairs), 18)
        self.assertTrue(all(not r["saved_step0_path"] for r in pairs
                            if r["method"] == "DQ-Adam"))
        nominal = resolved_model_state(torch.load(experiment.prior.NOMINAL / "model.pt",
                                                  map_location="cpu", weights_only=True))
        digest = hashlib.sha256()
        for key in sorted(nominal, key=str):
            value = nominal[key].detach().cpu().contiguous()
            digest.update(str(key).encode())
            digest.update(str((value.dtype, value.shape)).encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        self.assertEqual(digest.hexdigest(), info["initial_model_tree_hash"])
        predictor = [key for key in nominal if key.startswith("_dynamics.")]
        self.assertTrue(predictor)
        for row in pairs:
            if not row["saved_step0_path"]:
                continue
            state = resolved_model_state(torch.load(row["saved_step0_path"],
                                                    map_location="cpu", weights_only=True),nominal)
            self.assertTrue(all(torch.equal(state[key], nominal[key]) for key in predictor))

    def test_method_summary_keeps_seed_level_residuals(self):
        rows = []
        for seed, extra in zip(experiment.SEEDS, (0.0, 0.1, -0.1)):
            a = -1.0
            b = 2.0 + extra
            c = 1.0 + extra
            rows.append(dict(family="bthigh_damping", method="D-SAM", law="nominal",
                             adaptation_seed=seed, first_order_term=a,
                             second_order_term=b, measured_loss_change=c,
                             taylor_prediction=a+b, first_order_residual=c-a,
                             taylor_residual=c-a-b))
        result = experiment.method_summary(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["taylor_improved_seeds"], 3)
        self.assertEqual(result[0]["taylor_sign_agreement"], 3)
        self.assertEqual(result[0]["first_order_sign_agreement"], 0)
        self.assertAlmostEqual(result[0]["mean_abs_taylor_residual"], 0)


if __name__ == "__main__":
    unittest.main()

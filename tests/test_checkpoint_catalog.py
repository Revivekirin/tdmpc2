"""Catalog only selects explicitly listed historical runs and saved snapshots."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.checkpoint_catalog import catalog, write_catalog


class CheckpointCatalogTests(unittest.TestCase):
    def test_exact_run_boundary_and_independent_statuses(self):
        base = dict(shift_parameter="torso_mass", shift_value=1.5,
                    adaptation_seed=1, environment_steps=300,
                    method="dynamics_q", static_status="PASS", load_status="NOT_RUN",
                    evaluation_eligibility="ELIGIBLE", issues=[],
                    checkpoint_sha256="sha", parent_checkpoint_sha256="parent",
                    logical_path="/snapshot.pt")
        inventory = [dict(base, checkpoint_id="one", run_id="runs/seed1"),
                     dict(base, checkpoint_id="ten", run_id="runs/seed10")]
        config = dict(shift_parameter="torso_mass", shift_value=1.5,
                      adaptation_seed=1, cohorts=[dict(label="DQ", run_prefix="runs/seed1/"),
                                                  dict(label="not-trained", run_prefix="absent")])
        evidence = dict(status="PASS", checkpoints=[dict(checkpoint_id="one")])
        report = catalog(inventory, config, evidence)
        self.assertEqual(len(report["selected"]), 1)
        self.assertEqual(report["selected"][0]["checkpoint_id"], "one")
        self.assertEqual(report["selected"][0]["selection_status"], "REAL_EVAL_PASS")
        self.assertEqual(report["missing"][0]["status"], "NO_CHECKPOINT_IN_INVENTORY")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inventory_path = root / "inventory.json"
            config_path = root / "config.json"
            evidence_path = root / "evidence.json"
            inventory_path.write_text(json.dumps(inventory))
            config_path.write_text(json.dumps(config))
            evidence_path.write_text(json.dumps(evidence))
            write_catalog(report, root / "output", inventory_path, config_path, evidence_path)
            self.assertIn("REAL_EVAL_PASS", (root / "output/cohort_checkpoints.csv").read_text())
            self.assertTrue((root / "output/whole_inventory.svg").is_file())

    def test_missing_and_fail_do_not_become_pass(self):
        row = dict(checkpoint_id="bad", run_id="run", static_status="FAIL",
                   load_status="NOT_RUN", evaluation_eligibility="UNVERIFIED",
                   shift_parameter="mass", shift_value=1.5, adaptation_seed=1,
                   logical_path="/bad.pt", checkpoint_sha256="bad")
        config = dict(shift_parameter="mass", shift_value=1.5, adaptation_seed=1,
                      cohorts=[dict(label="bad", run_prefix="run")])
        report = catalog([row], config, dict(status="PASS", checkpoints=[dict(checkpoint_id="bad")]))
        self.assertEqual(report["selected"][0]["selection_status"], "FAIL")


if __name__ == "__main__":
    unittest.main()

"""Small CPU-only checks of checkpoint discovery and integrity."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.checkpoint_audit import audit, write_inventory


class CheckpointAuditTests(unittest.TestCase):
    def test_nominal_hash_and_missing_optimizer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint-000000100"
            checkpoint.mkdir()
            model = checkpoint / "model.pt"
            model.write_bytes(b"small fixture")
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            (checkpoint / "metadata.json").write_text(json.dumps(dict(
                model_sha256=digest, environment_transitions=100,
                config=dict(task="nsgym-halfcheetah", nsgym=dict(mode="nominal")))))
            (root / "completion.json").write_text('{"status":"PASS"}')
            row = audit(root)["checkpoints"][0]
            self.assertEqual(row["environment_steps"], 100)
            self.assertEqual(row["method"], "nominal")
            self.assertIn("MISSING_OPTIMIZERS", row["issues"])
            self.assertEqual(row["static_status"], "UNVERIFIED")
            (checkpoint / "optimizers.pt").write_bytes(b"optimizer fixture")
            (checkpoint / "manifest.json").write_text(json.dumps(
                dict(source_revision="historical", source_hashes={"runner.py": "old"})))
            self.assertEqual(audit(root)["checkpoints"][0]["static_status"], "PASS")
            (checkpoint / "metadata.json").write_text(json.dumps(dict(model_sha256="wrong")))
            self.assertEqual(audit(root)["checkpoints"][0]["static_status"], "FAIL")

    def test_nested_snapshot_partial_and_alias(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "runs" / "stream"
            run.mkdir(parents=True)
            snapshot = run / "snapshot-0000300.pt"
            snapshot.write_bytes(b"snapshot")
            (run / "manifest.json").write_text(json.dumps(dict(
                identity=dict(method="dynamics_q", parameter="torso_mass",
                              severity=2, adaptation_seed=17),
                configuration=dict(task="nsgym-halfcheetah", sam_radius=0.01,
                                   snapshot_budgets=[0, 300]),
                checkpoint_sha256="nominal-id")))
            (run / "completion.json").write_text('{"status":"PARTIAL"}')
            (root / "alias.pt").symlink_to(snapshot)
            (root / "snapshot-0000300.pt").symlink_to(snapshot)
            (root / "broken").symlink_to(root / "missing")
            (root / "cycle").symlink_to(root / "cycle")
            report = audit(root)
            self.assertEqual(len(report["checkpoints"]), 1)
            row = report["checkpoints"][0]
            self.assertEqual(row["environment_steps"], 300)
            self.assertEqual(row["run_completion_status"], "PARTIAL")
            self.assertEqual(row["sam_radius_train"], 0.01)
            self.assertEqual(row["evaluation_eligibility"], "LOAD_REQUIRED")
            self.assertTrue(any(issue["code"] == "DUPLICATE_ALIAS" for issue in report["issues"]))
            self.assertTrue(any(issue["code"] == "MISSING_SNAPSHOT" and issue["detail"] == "0"
                                for issue in report["issues"]))
            self.assertEqual(sum(issue["code"] == "BROKEN_OR_CYCLIC_SYMLINK"
                                 for issue in report["issues"]), 2)
            output = root.parent / (root.name + "-audit")
            write_inventory(report, output)
            self.assertTrue((output / "checkpoint_inventory.csv").is_file())
            self.assertTrue((output / "method_coverage.csv").is_file())

    def test_external_directory_link_not_followed(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "root"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()
            (outside / "model.pt").write_bytes(b"outside")
            (root / "outside").symlink_to(outside)
            report = audit(root)
            self.assertEqual(report["checkpoints"], [])
            self.assertEqual(report["issues"][0]["code"], "EXTERNAL_SYMLINK")

    def test_internal_directory_alias_is_not_counted_twice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            run.mkdir()
            snapshot = run / "snapshot-0000000.pt"
            snapshot.write_bytes(b"saved")
            (run / "manifest.json").write_text(json.dumps(dict(
                identity=dict(method="decision"), configuration=dict(task="nsgym-halfcheetah"))))
            (run / "completion.json").write_text('{"status":"PASS"}')
            (root / "alias").symlink_to(run, target_is_directory=True)
            (run / "back").symlink_to(root, target_is_directory=True)
            report = audit(root)
            self.assertEqual(report["summary"]["discovered"], 2)
            self.assertEqual(report["summary"]["unique_checkpoints"], 1)
            self.assertEqual(len(report["checkpoints"][0]["logical_aliases"]), 2)
            self.assertTrue(any(issue["code"] == "SYMLINK_CYCLE" for issue in report["issues"]))


if __name__ == "__main__":
    unittest.main()

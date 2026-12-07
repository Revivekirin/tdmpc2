"""Saved evaluation review checks identities and actual raw records."""

import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.evaluation_plan import digest
from research.dynamics_shift.evaluation_review import inspect, write_review


class EvaluationReviewTests(unittest.TestCase):
    def test_saved_control_and_prediction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation = root / "eval"
            (evaluation / "tables").mkdir(parents=True)
            (evaluation / "raw/control").mkdir(parents=True)
            (evaluation / "raw/prediction").mkdir(parents=True)
            checkpoint = root / "snapshot.pt"
            checkpoint.write_bytes(b"checkpoint")
            bank_dir = root / "bank"
            bank_dir.mkdir()
            bank = bank_dir / "trajectory.npz"
            bank.write_bytes(b"bank fixture")
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            bank_sha = hashlib.sha256(bank.read_bytes()).hexdigest()
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps([dict(checkpoint_id="cp", checkpoint_sha256=checkpoint_sha,
                                                   method="dynamics_q", run_id="run", adaptation_seed=17)]))
            (evaluation / "audit_reference.json").write_text(json.dumps(dict(
                inventory=str(inventory), inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest())))
            protocol = dict(evaluation=dict(episode_horizon=1000))
            (evaluation / "evaluation_protocol.json").write_text(json.dumps(protocol))
            jobs = [dict(job_id="control", checkpoint_id="cp", checkpoint_path=str(checkpoint),
                         metric="control", environment=dict(mode="nominal"), evaluation_seed=10),
                    dict(job_id="prediction", checkpoint_id="cp", checkpoint_path=str(checkpoint),
                         metric="prediction", environment=dict(mode="nominal"), evaluation_seed=11,
                         bank_dir=str(bank_dir), bank_file=bank.name, bank_sha256=bank_sha)]
            (evaluation / "evaluation_plan.json").write_text(json.dumps(dict(
                protocol_sha256=digest(protocol), jobs=jobs)))
            (evaluation / "execution_status.json").write_text(json.dumps({
                "control": dict(status="PASS"), "prediction": dict(status="PASS")}))
            (evaluation / "raw/control/control.json").write_text(json.dumps(dict(
                job_id="control", checkpoint_id="cp", evaluation_seed=10,
                evaluation_environment=dict(mode="nominal"), episode_length=100,
                episode_return=25.0, discounted_return=20.0)))
            (evaluation / "raw/prediction/prediction.json").write_text(json.dumps(dict(
                job_id="prediction", checkpoint_id="cp", bank_seed=11, bank_sha256=bank_sha,
                metrics=[dict(start=0, horizon=1, latent_mse=0.3)])))
            for name in ("control_episodes", "prediction_metrics"):
                with (evaluation / "tables" / (name + ".csv")).open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["placeholder"])
                    writer.writerow(["fixture"])
            report = inspect(evaluation, inventory)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["adaptation_seed_count"], 1)
            self.assertEqual(report["paired_comparison_rows"], 0)
            self.assertEqual(len(report["prediction"]), 1)
            write_review(report, root / "review")
            self.assertTrue((root / "review/control_verified.csv").is_file())
            bank.write_bytes(b"changed")
            self.assertIn("BANK_SOURCE_HASH_MISMATCH",
                          {problem["status"] for problem in inspect(evaluation, inventory)["problems"]})


if __name__ == "__main__":
    unittest.main()

"""CPU-only selection and planning contracts."""

from pathlib import Path
import hashlib
import json
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.evaluation_plan import make_plan


class EvaluationPlanTests(unittest.TestCase):
    def test_selection_and_job_count(self):
        inventory = [
            dict(checkpoint_id="a", resolved_path="/a", method="dynamics_q",
                 environment_steps=300, adaptation_seed=1,
                 evaluation_eligibility="ELIGIBLE"),
            dict(checkpoint_id="b", resolved_path="/b", method="frozen",
                 environment_steps=300, adaptation_seed=2,
                 evaluation_eligibility="UNVERIFIED"),
        ]
        protocol = dict(selection=dict(methods=["dynamics_q"]),
                        evaluation=dict(evaluation_seeds=[3, 4], episode_horizon=50,
                                        conditions=[dict(mode="nominal"), dict(mode="shifted")]))
        with TemporaryDirectory() as directory:
            bank = Path(directory)
            source = bank / "sample.npz"
            source.write_bytes(b"fixture")
            (bank / "dataset_index.json").write_text(json.dumps([dict(
                file=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                seed=101, condition=dict(mode="nominal"))]))
            (bank / "manifest.json").write_text(json.dumps(
                dict(expected_checkpoint_sha256="nominal-fixture")))
            (bank / "completion.json").write_text('{"status":"PASS"}')
            plan = make_plan(inventory, protocol, ["control", "prediction"], bank_dir=bank)
        self.assertEqual(plan["checkpoint_count"], 1)
        self.assertEqual(plan["job_count"], 5)
        self.assertEqual(plan["estimated_episodes"], 4)
        self.assertEqual(plan["estimated_control_transitions"], 200)
        self.assertEqual(plan["prediction_bank_files"], 1)
        self.assertEqual(len({job["job_id"] for job in plan["jobs"]}), 5)

    def test_missing_condition_rejected(self):
        with self.assertRaises(ValueError):
            make_plan([], dict(evaluation=dict(evaluation_seeds=[1], episode_horizon=50)), ["control"])


if __name__ == "__main__":
    unittest.main()

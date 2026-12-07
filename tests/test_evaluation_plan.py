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
            geometry = make_plan(inventory, dict(protocol,
                selection=dict(methods=["dynamics_q"], bank_seeds=[101])),
                ["geometry"], bank_dir=bank)
        self.assertEqual(plan["checkpoint_count"], 1)
        self.assertEqual(plan["job_count"], 5)
        self.assertEqual(plan["estimated_episodes"], 4)
        self.assertEqual(plan["estimated_control_transitions"], 200)
        self.assertEqual(plan["prediction_bank_files"], 1)
        self.assertEqual(len({job["job_id"] for job in plan["jobs"]}), 5)
        self.assertEqual(geometry["job_count"], 1)
        self.assertEqual(geometry["jobs"][0]["metric"], "geometry")

    def test_missing_condition_rejected(self):
        with self.assertRaises(ValueError):
            make_plan([], dict(evaluation=dict(evaluation_seeds=[1], episode_horizon=50)), ["control"])

    def test_bank_condition_filter(self):
        inventory = [dict(checkpoint_id="a", resolved_path="/a", evaluation_eligibility="ELIGIBLE")]
        protocol = dict(selection=dict(bank_seeds=[10], bank_parameters=["torso_mass"],
                                       bank_severities=[1.5]),
                        evaluation=dict(evaluation_seeds=[1], episode_horizon=10))
        with TemporaryDirectory() as directory:
            bank = Path(directory)
            source = bank / "sample.npz"
            source.write_bytes(b"fixture")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            (bank / "dataset_index.json").write_text(json.dumps([
                dict(file=source.name, sha256=digest, seed=10,
                     condition=dict(parameter="torso_mass", severity=1.5)),
                dict(file=source.name, sha256=digest, seed=11,
                     condition=dict(parameter="torso_mass", severity=2.0))]))
            (bank / "manifest.json").write_text('{"expected_checkpoint_sha256":"nominal"}')
            (bank / "completion.json").write_text('{"status":"PASS"}')
            plan = make_plan(inventory, protocol, ["prediction"], bank_dir=bank)
        self.assertEqual(plan["job_count"], 1)
        self.assertEqual(plan["jobs"][0]["environment"]["severity"], 1.5)

    def test_run_prefix_matches_exact_directory_with_trailing_slash(self):
        inventory = [dict(checkpoint_id="a", resolved_path="/a", run_id="runs/seed1",
                          evaluation_eligibility="ELIGIBLE"),
                     dict(checkpoint_id="b", resolved_path="/b", run_id="runs/seed10",
                          evaluation_eligibility="ELIGIBLE")]
        protocol = dict(selection=dict(run_prefixes=["runs/seed1/"]),
                        evaluation=dict(evaluation_seeds=[1], episode_horizon=10,
                                        conditions=[dict(mode="nominal")]))
        plan = make_plan(inventory, protocol, ["control"])
        self.assertEqual(plan["checkpoint_count"], 1)
        self.assertEqual(plan["jobs"][0]["checkpoint_id"], "a")


if __name__ == "__main__":
    unittest.main()

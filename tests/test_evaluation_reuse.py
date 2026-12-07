"""Completed raw jobs are reused only under the same measured protocol."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.evaluation_reuse import reusable_results


class ReuseTests(unittest.TestCase):
    def test_exact_control_identity_and_protocol(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw/control").mkdir(parents=True)
            condition = dict(mode="fixed", parameter="torso_mass", severity=1.5)
            old = dict(job_id="old", checkpoint_id="checkpoint", metric="control",
                       environment=condition, evaluation_seed=17)
            newer = dict(old, job_id="new")
            protocol = dict(evaluation=dict(episode_horizon=1000, discount=0.995,
                                            deterministic=True), prediction=dict(horizons=[1, 3]))
            (root / "manifest.json").write_text('{"nominal_checkpoint_sha256":"nominal"}')
            (root / "evaluation_protocol.json").write_text(json.dumps(protocol))
            (root / "evaluation_plan.json").write_text(json.dumps(dict(jobs=[old])))
            (root / "execution_status.json").write_text('{"old":{"status":"PASS"}}')
            (root / "raw/control/old.json").write_text(json.dumps(dict(
                job_id="old", checkpoint_id="checkpoint", evaluation_environment=condition,
                evaluation_seed=17, episode_return=123.0)))
            reused = reusable_results(root, [newer], protocol, "nominal")
            self.assertEqual(reused["new"]["episode_return"], 123.0)
            self.assertEqual(reused["new"]["reused_from_job_id"], "old")
            changed = dict(protocol, evaluation=dict(protocol["evaluation"], discount=0.9))
            self.assertEqual(reusable_results(root, [newer], changed, "nominal"), {})
            with self.assertRaises(ValueError):
                reusable_results(root, [newer], protocol, "different")


if __name__ == "__main__":
    unittest.main()

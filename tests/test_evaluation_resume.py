"""CPU fixture checks that completed jobs are reused and partial raw files rerun."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.evaluate_nsgym_checkpoints import main


class ResumeTests(unittest.TestCase):
    def test_reuses_complete_job_and_reruns_partial_record(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            nominal = root / "nominal"
            nominal.mkdir()
            (nominal / "model.pt").write_bytes(b"model fixture")
            (nominal / "optimizers.pt").write_bytes(b"optimizer fixture")
            digest = hashlib.sha256((nominal / "model.pt").read_bytes()).hexdigest()
            (nominal / "metadata.json").write_text(json.dumps(dict(model_sha256=digest)))
            snapshot = root / "snapshot.pt"
            snapshot.write_bytes(b"adapted fixture")
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps([dict(
                checkpoint_id="fixture", run_id="run", method="dynamics_q",
                resolved_path=str(snapshot), checkpoint_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                parent_checkpoint_sha256=digest, evaluation_eligibility="ELIGIBLE",
                shift_parameter="torso_mass", shift_value=1.5,
                adaptation_seed=17, environment_steps=3000)]))
            config = root / "protocol.json"
            config.write_text(json.dumps(dict(selection=dict(comparison_group="fixture"),
                evaluation=dict(evaluation_seeds=[10], episode_horizon=10,
                                discount=0.995, deterministic=True,
                                conditions=[dict(mode="nominal", task="nsgym-halfcheetah")]))))
            output = root / "evaluation"
            arguments = ["evaluate_nsgym_checkpoints.py", "--inventory", str(inventory),
                         "--config", str(config), "--output-dir", str(output),
                         "--nominal-checkpoint", str(nominal), "--device", "cuda"]
            calls = []
            def fake_control(job, *args, **kwargs):
                calls.append(job["job_id"])
                return dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                            evaluation_seed=10, episode_return=5.0, discounted_return=4.0,
                            episode_length=10, terminated=False, truncated=True)
            with patch("research.dynamics_shift.checkpoint_control_runner.control_job", fake_control):
                with patch.object(sys, "argv", arguments):
                    self.assertEqual(main(), 0)
                with patch.object(sys, "argv", arguments + ["--resume"]):
                    self.assertEqual(main(), 0)
                self.assertEqual(len(calls), 1)
                raw = next((output / "raw/control").glob("*.json"))
                raw.write_text("{incomplete")
                with patch.object(sys, "argv", arguments + ["--resume"]):
                    self.assertEqual(main(), 0)
                self.assertEqual(len(calls), 2)
                self.assertEqual(json.loads(raw.read_text())["episode_return"], 5.0)
                snapshot.write_bytes(b"changed adapted fixture")
                with patch.object(sys, "argv", arguments + ["--resume"]):
                    self.assertEqual(main(), 1)
                self.assertEqual(len(calls), 2)
                statuses = json.loads((output / "execution_status.json").read_text())
                self.assertEqual(next(iter(statuses.values()))["reason"], "CHECKPOINT_HASH_CHANGED")
                snapshot.write_bytes(b"adapted fixture")
                changed_protocol = json.loads(config.read_text())
                changed_protocol["evaluation"]["evaluation_seeds"] = [11]
                config.write_text(json.dumps(changed_protocol))
                with patch.object(sys, "argv", arguments + ["--resume"]):
                    with self.assertRaises(SystemExit):
                        main()


if __name__ == "__main__":
    unittest.main()

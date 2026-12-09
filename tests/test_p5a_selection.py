"""P5-A covers representative methods at 0, 3k and 10k without training."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift import p5a_selection as p5a


class P5ASelectionTests(unittest.TestCase):
    def test_representative_plan_has_195_model_bank_jobs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            nominal = root / "nominal"
            nominal_bank = root / "bank"
            shifted_bank = root / "shifted-bank"
            for path in (nominal, nominal_bank, shifted_bank):
                path.mkdir()
            (nominal_bank / "dataset_index.json").write_text(json.dumps([dict(
                file="nominal.npz", sha256="nominal-sha", seed=41000001,
                condition=dict(schedule="nominal", parameter="torso_mass", severity=1.0))]))
            (shifted_bank / "dataset_index.json").write_text(json.dumps([
                dict(file=f"{parameter}.npz", sha256=f"{parameter}-sha", seed=43000001,
                     condition=dict(schedule="fixed", parameter=parameter, severity=severity))
                for parameter, severity in sorted(p5a.p4a.REPRESENTATIVE_SHIFTS)]))
            methods = ("D1-Adam", "D1-SAM", "DQ1-Adam", "DQ1-SAM",
                       "DH-Adam", "DH-SAM", "DQH-Adam", "DQH-SAM")
            tasks = [dict(experiment="e2-shifted", method=method,
                          parameter=parameter, severity=severity,
                          seed=seed, radius=0.01 if method.endswith("SAM") else 0.0)
                     for parameter, severity in sorted(p5a.p4a.REPRESENTATIVE_SHIFTS)
                     for method in methods for seed in (42000001, 42000002, 42000003)]
            digest = lambda path: hashlib.sha256(str(path).encode()).hexdigest()
            queue = dict(tasks=tasks, reused={}, nominal_sha256=digest(nominal / "model.pt"))
            with (patch.object(p5a.p4a, "file_sha", side_effect=digest),
                  patch.object(p5a.p4a, "completed_child", return_value=({}, {})),
                  patch.object(p5a, "bank_provenance", return_value=dict(
                      expected_checkpoint_sha256=queue["nominal_sha256"]))):
                jobs = p5a.propagation_jobs(root, queue, nominal, nominal_bank,
                                             shifted_bank, start_stride=100,
                                             jacobian_iterations=3)
            self.assertEqual(len(jobs), 195)
            self.assertEqual({job["environment_steps"] for job in jobs}, {0, 3000, 10000})
            self.assertEqual(len({job["job_id"] for job in jobs}), 195)


if __name__ == "__main__":
    unittest.main()

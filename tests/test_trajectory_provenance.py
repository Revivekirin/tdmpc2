import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.trajectory_provenance import optimizer_step_rows


class OptimizerStepRowsTest(unittest.TestCase):
    def test_reads_exact_snapshot_counters_without_interpolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "training.jsonl").write_text(
                json.dumps({"global_step": 300, "dynamics_steps": 10, "q_steps": 9}) + "\n")
            rows = [dict(checkpoint_id=str(step), label="DQ", environment_steps=step,
                         local_source_path=str(root / f"snapshot-{step}.pt"),
                         catalog_load_status="PASS") for step in (0, 250, 300)]
            result = optimizer_step_rows(rows)
            self.assertEqual([row["counter_status"] for row in result],
                             ["ZERO_STEP_VALIDATED", "NOT_RECORDED", "RECORDED"])
            self.assertIsNone(result[1]["dynamics_optimizer_steps"])
            self.assertEqual(result[2]["dynamics_optimizer_steps"], 10)
            self.assertEqual(result[2]["q_optimizer_steps"], 9)

    def test_reads_online_csv_counter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (root / "online_steps.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["adaptation_steps", "gradient_updates"])
                writer.writeheader()
                writer.writerow(dict(adaptation_steps=250, gradient_updates=8))
            row = dict(checkpoint_id="d", label="D1", environment_steps=250,
                       local_source_path=str(root / "snapshot.pt"),
                       catalog_load_status="PASS")
            self.assertEqual(optimizer_step_rows([row])[0]["dynamics_optimizer_steps"], 8)


if __name__ == "__main__":
    unittest.main()

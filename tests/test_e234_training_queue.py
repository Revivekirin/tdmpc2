"""Campaign identity and launch contract checks without GPU dependencies."""

import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/launch_e234_training.py"
spec = importlib.util.spec_from_file_location("launch_e234_training", SCRIPT)
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


class CampaignQueueTest(unittest.TestCase):
    def test_plan_and_status_without_gpu_or_training(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            nominal = temporary / "nominal"
            (nominal / "model.pt").parent.mkdir()
            (nominal / "model.pt").write_bytes(b"test-model")
            reference = temporary / "reference"
            for bank in ("bank", "nonstationary-fixed"):
                (reference / bank).mkdir(parents=True)
                (reference / bank / "dataset_index.json").write_text("[]")
            output = temporary / "queue"
            with (patch.object(campaign, "NOMINAL", nominal),
                  patch.object(campaign, "REFERENCE", reference),
                  patch.object(campaign, "clean_revision", return_value="test-revision"),
                  patch.object(campaign.sys, "argv", ["launcher", "plan", "--output-root", str(output)]),
                  patch("sys.stdout", new_callable=io.StringIO) as stdout):
                campaign.main()
                result = json.loads(stdout.getvalue())
            self.assertEqual((result["targets"], result["pending"]), (288, 288))
            self.assertEqual(result["complete"], 0)
            with (patch.object(campaign.sys, "argv", ["launcher", "status", "--output-root", str(output)]),
                  patch("sys.stdout", new_callable=io.StringIO) as stdout):
                campaign.main()
                result = json.loads(stdout.getvalue())
            self.assertEqual(result["counts"]["pending"], 288)

    def test_exact_scope_and_no_duplicate_reference_runs(self):
        tasks = campaign.tasks()
        self.assertEqual(len(tasks), 288)
        self.assertEqual(len({campaign.task_id(task) for task in tasks}), 288)
        self.assertEqual([sum(t["experiment"] == stage for t in tasks) for stage in
                          ("e2-shifted", "e3-nominal", "e4-sam-radius")], [240, 24, 24])
        self.assertTrue(all(t["severity"] != 1.0 for t in tasks if t["experiment"] == "e2-shifted"))
        self.assertTrue(all(t["severity"] == 1.0 for t in tasks if t["experiment"] == "e3-nominal"))
        self.assertTrue(all(t["method"] == "D1-SAM" and t["radius"] != .01 for t in tasks
                            if t["experiment"] == "e4-sam-radius"))

    def test_requested_optimizer_contract(self):
        for method in campaign.METHODS:
            task = next(t for t in campaign.tasks() if t["method"] == method)
            config = campaign.expected_config(task)
            if method.startswith("D1-"):
                self.assertEqual((config["lr"], config["grad_clip"],
                                  config["update_every_decisions"]), (.0001, 10.0, 25))
            else:
                self.assertEqual((config["dynamics_lr"], config["q_lr"],
                                  config["dynamics_grad_clip"], config["q_grad_clip"],
                                  config["update_every"]), (.0001, .0003, 10.0, 10.0, 25))
            self.assertEqual(config["batch_size"], 64)
            self.assertEqual(config["warmup"], 64)
            self.assertEqual(config.get("transitions", config.get("horizon", 0) *
                                   config.get("episodes_per_stream", 0)), 10000)


if __name__ == "__main__":
    unittest.main()

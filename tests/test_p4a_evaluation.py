"""P4-A selection tests use completed fixture files without a GPU."""

import csv
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift import p4a_evaluation as p4


TASK = dict(experiment="e2-shifted", method="D1-Adam", parameter="torso_mass",
            severity=1.5, seed=42000001, radius=0.0)


class P4AEvaluationTests(unittest.TestCase):
    def test_prediction_pending_groups_share_one_checkpoint_and_condition(self):
        source = Path(__file__).resolve().parents[1] / "scripts/evaluate_p4a_checkpoints.py"
        spec = importlib.util.spec_from_file_location("evaluate_p4a_checkpoints", source)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        base = dict(metric="prediction", checkpoint_path="snapshot.pt",
                    checkpoint_id="sha", environment=dict(mode="fixed"), bank_dir="bank")
        jobs = [dict(base, job_id=str(index)) for index in range(20)]
        jobs.append(dict(base, job_id="next", checkpoint_id="other-sha"))
        self.assertEqual([len(group) for group in script.pending_groups(jobs)], [20, 1])

    def test_reduced_control_scope_has_requested_job_counts(self):
        queue_path = (Path(__file__).resolve().parents[1] /
                      "results/nsgym/analysis/p4a-migrate-20261208-v1/e234-v3/queue.json")
        if not queue_path.is_file():
            self.skipTest("Transferred P3 queue is not available")
        tasks = json.loads(queue_path.read_text())["tasks"]
        final = sum(len(p4.conditions(task)) * len(p4.EVAL_SEEDS) for task in tasks)
        selected = sum(len(p4.control_budgets(task)) * len(p4.conditions(task)) *
                       len(p4.EVAL_SEEDS) for task in tasks)
        frozen = 33
        self.assertEqual((final + frozen, selected + frozen), (1833, 2841))
        self.assertEqual(p4.control_budgets(dict(TASK, experiment="e4-sam-radius")), (10000,))
        self.assertEqual(p4.control_budgets(dict(TASK, severity=0.75)), (10000,))

    def test_priority_places_final_control_before_prediction_and_intermediate(self):
        base = dict(experiment="e2-shifted", parameter="torso_mass", severity=1.5,
                    method="D1-Adam", adaptation_seed=42000001,
                    environment=dict(mode="nominal"), evaluation_seed=43000001)
        jobs = [dict(base, metric="prediction", environment_steps=10000),
                dict(base, metric="control", environment_steps=3000),
                dict(base, metric="control", environment_steps=10000)]
        self.assertEqual([job["environment_steps"] for job in sorted(jobs, key=p4.job_priority)],
                         [10000, 3000, 10000])

    def test_completed_queue_reuses_online_curve_without_reading_training_logs(self):
        source = Path(__file__).resolve().parents[1] / "scripts/evaluate_p4a_checkpoints.py"
        spec = importlib.util.spec_from_file_location("evaluate_p4a_checkpoints", source)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            (root / "queue_completion.json").write_text(json.dumps(dict(status="PASS")))
            script.write_csv(output / "tables/online_reward.csv", [dict(reward=1)])
            script.write_csv(output / "tables/online_reward_curve.csv", [dict(
                experiment="e2-shifted", method="D1-Adam", radius=0.0,
                parameter="torso_mass", severity=1.5, environment_steps=100,
                optimizer_steps=3, mean_reward=2.5, seed_count=3)])
            with patch.object(script, "online_rows", side_effect=AssertionError("reread")):
                points = script.write_online(output, root, dict(tasks=[]), "sha")
            self.assertEqual(points[0]["mean_reward"], 2.5)
            self.assertEqual(points[0]["environment_steps"], 100)

    def test_aggregate_writes_measured_control_table_and_figure(self):
        source = Path(__file__).resolve().parents[1] / "scripts/evaluate_p4a_checkpoints.py"
        spec = importlib.util.spec_from_file_location("evaluate_p4a_checkpoints", source)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir()
            condition = dict(mode="fixed", task="nsgym-halfcheetah",
                             parameter="torso_mass", severity=1.5)
            jobs = []
            for budget in (3000, 5000):
                identifier = f"measured-{budget}"
                jobs.append(dict(job_id=identifier, checkpoint_id=f"sha-{budget}",
                    metric="control", experiment="e2-shifted", method="D1-Adam",
                    radius=0.0, parameter="torso_mass", severity=1.5,
                    adaptation_seed=42000001, environment_steps=budget,
                    optimizer_steps=budget // 25, snapshot_sha256=f"sha-{budget}",
                    evaluation_seed=43000001, environment=condition))
                script.atomic_json(output / "raw/control" / (identifier + ".json"), dict(
                    job_id=identifier, checkpoint_id=f"sha-{budget}",
                    evaluation_environment=condition, evaluation_seed=43000001,
                    episode_return=float(budget), discounted_return=float(budget),
                    episode_length=1000))
            result = script.aggregate(output, Path(directory), dict(tasks=[]), "sha", jobs, [])
            self.assertEqual(result["control_rows"], 2)
            self.assertTrue((output / "tables/control_metrics.csv").is_file())
            self.assertGreater(result["figure_count"], 0)

    def test_wait_for_completed_child_and_select_exact_saved_budgets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = dict(tasks=[TASK], reused={})
            child = root / "runs" / p4.task_id(TASK) / p4.child_name(TASK)
            jobs, waiting, monitor = p4.evaluation_jobs(root, queue, "nominal-sha", root, root)
            self.assertEqual((len(jobs), len(waiting), len(monitor)), (0, 3, 0))
            child.mkdir(parents=True)
            (child / "manifest.json").write_text(json.dumps(dict(
                identity=dict(method="decision", schedule="fixed", parameter="torso_mass",
                              severity=1.5, adaptation_seed=42000001),
                checkpoint_sha256="nominal-sha",
                configuration=dict(predictor_update_strategy="adam", sam_radius=0.0))))
            (child / "completion.json").write_text(json.dumps(dict(
                status="PASS", metrics=dict(adaptation_transitions=10000))))
            with (child / "environment_steps.jsonl").open("w") as stream:
                for budget in p4.BUDGETS:
                    stream.write(json.dumps(dict(adaptation_steps=budget,
                                                 gradient_updates=budget // 25)) + "\n")
                    (child / f"snapshot-{budget:07d}.pt").write_bytes(str(budget).encode())
            condition = json.dumps(dict(schedule="fixed", parameter="torso_mass", severity=1.5))
            with (child / "training_prediction.csv").open("w", newline="") as stream:
                fields = ("environment_steps", "subset", "adaptation_seed", "bank_label",
                          "bank_condition", "bank_seed", "bank_sha256", "horizon",
                          "mean_latent_mse", "start_count")
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for budget in p4.BUDGETS:
                    for label, bank_condition in (("nominal", json.dumps(dict(schedule="nominal", severity=1.0))),
                                                  ("shifted", condition)):
                        for horizon in (1, 3):
                            writer.writerow(dict(environment_steps=budget, subset="monitor",
                                adaptation_seed=TASK["seed"], bank_label=label,
                                bank_condition=bank_condition, bank_seed=43000001,
                                bank_sha256="bank-sha", horizon=horizon,
                                mean_latent_mse=0.1, start_count=10))
            jobs, waiting, monitor = p4.evaluation_jobs(root, queue, "nominal-sha", root, root)
            self.assertEqual((len(jobs), len(waiting), len(monitor)), (18, 0, 12))
            self.assertEqual({j["environment_steps"] for j in jobs}, set(p4.BUDGETS))
            self.assertEqual({j["optimizer_steps"] for j in jobs}, {120, 200, 400})
            self.assertEqual(len(p4.frozen_jobs(queue, root / "nominal.pt", "nominal-sha")), 6)

    def test_nominal_adaptation_monitor_does_not_cover_representative_shift(self):
        monitor = dict(bank_label="shifted", bank_condition=json.dumps(
            dict(schedule="fixed", parameter="torso_mass", severity=1.0)))
        self.assertFalse(p4.monitor_covers(monitor, dict(mode="fixed", parameter="torso_mass", severity=1.5)))


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Read-only shifted/nominal control evaluation with a selected held-out seed count.

The historical task runners and objective bindings stay unchanged so completed
training snapshots retain their source-hash provenance. A reduced-seed result is
an exploratory evaluation, stored separately from the prescribed 20-seed result.
"""

import argparse
import csv
import math
from pathlib import Path
import time
import traceback


def selected_seeds(config, count):
    """Choose a deterministic prefix of the task's official held-out seeds."""
    available = config["evaluation_seeds"]
    if not available or len(set(available)) != len(available):
        raise ValueError("Invalid configured evaluation seeds")
    if count is None:
        count = len(available)
    if type(count) is not int or not 1 <= count <= len(available):
        raise ValueError(f"Evaluation seed count must be between 1 and {len(available)}")
    return list(available[:count])


def verify_completed(path, expected_sha, seeds, mode, digest):
    import run_dynamics_q as shared

    done = shared.read(path / "completion.json")
    data = path / f"{mode}.csv"
    if (done["status"] != "PASS" or done["rows"] != len(seeds) or
            done["snapshot_sha256"] != expected_sha or
            done["csv_sha256"] != digest(data) or
            done["optimizer_steps"] != 0 or done["replay_writes"] != 0):
        raise ValueError(f"Completed control result integrity mismatch: {path}")
    with data.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    field = "evaluation_seed" if "evaluation_seed" in rows[0] else "seed"
    if len(rows) != len(seeds) or [int(row[field]) for row in rows] != seeds:
        raise ValueError(f"Completed control result seed mismatch: {path}")


class HalfCheetah:
    task = "halfcheetah"

    def __init__(self, args):
        import run_dynamics_q as runner
        import run_halfcheetah_objective_matrix as objective

        if args.ttt_runs is None:
            raise ValueError("HalfCheetah requires --ttt-runs")
        runner.ttt.dependencies()
        self.args, self.runner = args, runner
        self.config, self.reference_config = objective.configuration(args.config)
        self.seeds = selected_seeds(self.config, args.evaluation_seed_count)
        self.audit_path = args.audit / "audit.json"
        audit = runner.read(self.audit_path)
        if (audit["status"] != "PASS" or audit["configuration"] != self.config or
                not runner.sources_match(audit["source_hashes"]) or
                audit["checkpoint_sha256"] != runner.ttt.SHA or
                audit["reference"] != str(args.reference.resolve()) or
                len(audit["inventory"]) != 36):
            raise ValueError("HalfCheetah full-matrix audit mismatch")
        self.items = audit["inventory"]
        self.baseline = runner.preflight(args, self.reference_config)
        self.digest = runner.digest
        self.checkpoint_sha = runner.ttt.SHA
        self.source_hashes = runner.sources()

    def label(self, item):
        return self.runner.name(item)

    def snapshot_hash(self, item):
        return item["snapshot_sha256"]

    def evaluate(self, item):
        import numpy as np
        from training_support import tree_hash

        runner = self.runner
        agent, adapter = runner.load_final(self.args, self.config, item)
        before = tree_hash(runner.ttt.aux_state(agent))
        identity = {key: item[key] for key in
                    ("parameter", "severity", "adaptation_seed", "method", "schedule")}
        records = []
        with adapter.held_out():
            for seed in self.seeds:
                runner.ttt.seeded(seed)
                row = dict(**identity, evaluation_seed=seed, mode=self.args.mode,
                           evaluation_seed_count=len(self.seeds))
                condition = runner.identity_condition(identity)
                schedule = "nominal" if self.args.mode == "nominal" else "fixed"
                env = runner.ttt.environment(self.reference_config, condition, schedule)
                try:
                    data = [step[0] for step in runner.ttt.rollout(
                        agent, adapter, self.reference_config, condition, schedule, seed, env, 0, False)]
                    if len(data) != 1000 or not data[-1]["truncated"] or data[-1]["terminated"]:
                        raise ValueError("Incomplete HalfCheetah held-out episode")
                    actual = [step["actual_parameter"] for step in data]
                    expected = env.nominal_value * (1 if schedule == "nominal" else identity["severity"])
                    if not all(abs(value - expected) < 1e-10 for value in actual):
                        raise ValueError("HalfCheetah physical parameter changed")
                    frozen = self.baseline["episodes"][(identity["parameter"],
                        1. if schedule == "nominal" else identity["severity"], seed)]
                    episode_return = sum(step["reward"] for step in data)
                    row.update(episode_return=episode_return,
                        frozen_return=float(frozen["episode_return"]),
                        dq_minus_frozen=episode_return-float(frozen["episode_return"]),
                        return_per_step=episode_return/len(data),
                        forward_velocity=float(np.mean([step["velocity"] for step in data])),
                        control_cost=sum(step["control_cost"] for step in data),
                        action_saturation=float(np.mean([step["action_component_saturation"] for step in data])),
                        action_abs=float(np.mean([step["action_abs"] for step in data])),
                        actuator_force_rms=float(np.mean([step["actuator_force_rms"] for step in data])),
                        actuator_force_saturation=(float(np.mean([step["actuator_force_saturation"] for step in data]))
                            if data[0]["force_limited_count"] else None),
                        episode_length=len(data), terminated=False, truncated=True,
                        nominal_parameter=env.nominal_value,
                        actual_parameter_min=min(actual), actual_parameter_max=max(actual))
                finally:
                    env.close()
                if not all(math.isfinite(value) for value in row.values() if isinstance(value, float)):
                    raise ValueError("Nonfinite HalfCheetah control metric")
                records.append(row)
        if tree_hash(runner.ttt.aux_state(agent)) != before or self.digest(item["snapshot"]) != item["snapshot_sha256"]:
            raise ValueError("HalfCheetah evaluation changed optimizer or snapshot")
        return records


class Reacher:
    task = "reacher"

    def __init__(self, args):
        import run_reacher_dynamics_q as runner
        import run_reacher_objective_matrix as objective

        if args.runs is None or args.selection is None:
            raise ValueError("Reacher requires --runs and --selection")
        self.args, self.runner = args, runner
        self.config, self.base = objective.contract(args.config)
        self.seeds = selected_seeds(self.config, args.evaluation_seed_count)
        self.selection, _ = runner.inventory(args, self.config, self.base, require_model=True)
        self.audit_path = args.audit / "completion.json"
        audit = runner.r.read(self.audit_path)
        if (audit["status"] != "PASS" or audit["streams"] != 72 or
                audit["checkpoint_sha256"] != self.selection["model_sha256"] or
                not runner.sources_match(audit["source_hashes"])):
            raise ValueError("Reacher full-matrix audit mismatch")
        args.family = args.severity = args.seed = None
        self.items = runner.completed_items(args, self.config)
        if len(self.items) != 72:
            raise ValueError("Reacher requires all 72 completed streams")
        inventory = runner.r.csvread(args.audit / "inventory.csv")
        audited = {(row["family"], float(row["severity"]), int(row["adaptation_seed"])):
                   row["snapshot_sha256"] for row in inventory}
        expected = {(item["family"], float(item["severity"]), item["adaptation_seed"]):
                    self.snapshot_hash(item) for item in self.items}
        if len(inventory) != 72 or audited != expected:
            raise ValueError("Reacher audit inventory/snapshot mismatch")
        self.digest = runner.r.sha
        self.checkpoint_sha = self.selection["model_sha256"]
        self.source_hashes = runner.sources()

    def label(self, item):
        return self.runner.label(item)

    def snapshot_hash(self, item):
        done = self.runner.r.read(self.args.runs / self.label(item) / "completion.json")
        return done["snapshot_sha256"]

    def evaluate(self, item):
        runner = self.runner
        agent, adapter, done = runner.restore(
            self.selection, self.base, self.config, self.args.runs / self.label(item))
        records = []
        with adapter.held_out():
            condition = runner.condition(item)
            if self.args.mode == "nominal":
                condition = dict(condition, severity=1.)
            for seed in self.seeds:
                row, _ = runner.r.episode(agent, condition, seed)
                row.update(item)
                row.update(kind=self.args.mode, budget=self.config["transitions"],
                           evaluation_seed_count=len(self.seeds),
                           snapshot_sha256=done["snapshot_sha256"])
                records.append(row)
        snapshot = self.args.runs / self.label(item) / Path(done["snapshot"]).name
        if self.digest(snapshot) != done["snapshot_sha256"]:
            raise ValueError("Reacher snapshot changed during evaluation")
        return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("halfcheetah", "reacher"), required=True)
    parser.add_argument("--mode", choices=("shifted", "nominal"), required=True)
    parser.add_argument("--evaluation-seed-count", type=int, help="First N configured held-out seeds; default all 20")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--ttt-runs", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, help="First N models in a separate validation output")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    from run_full_joint_rl import gpu_status
    import os
    gpu = gpu_status(args.gpu, 8192, args.allow_shared_gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    task = HalfCheetah(args) if args.task == "halfcheetah" else Reacher(args)
    items = task.items[:args.limit] if args.limit else task.items

    import run_dynamics_q as shared
    source_hashes = dict(task.source_hashes)
    source_hashes[str(Path(__file__).resolve().relative_to(shared.ttt.ROOT))] = task.digest(__file__)
    manifest = dict(task=task.task, mode=args.mode, configuration=task.config,
        checkpoint_sha256=task.checkpoint_sha, audit_sha256=task.digest(task.audit_path),
        evaluation_seeds=task.seeds, evaluation_seed_selection="first_n_configured",
        complete_protocol=(len(task.seeds) == 20),
        identities=[task.label(item) for item in items], source_hashes=source_hashes)
    output = shared.open_stage(args.output, manifest, args.resume)
    passed, failed = [], []
    for item in items:
        label = task.label(item)
        path, skip = shared.destination(output, label)
        if skip:
            verify_completed(path, task.snapshot_hash(item), task.seeds, args.mode, task.digest)
            passed.append(label)
            print("SKIP", label, flush=True)
            continue
        started = time.perf_counter()
        try:
            rows = task.evaluate(item)
            if len(rows) != len(task.seeds):
                raise ValueError(f"Missing held-out evaluations: {label}")
            csv_path = path / f"{args.mode}.csv"
            shared.table(csv_path, rows)
            shared.write(path / "completion.json", dict(status="PASS", rows=len(rows),
                evaluation_seeds=task.seeds, snapshot_sha256=task.snapshot_hash(item),
                csv_sha256=task.digest(csv_path), optimizer_steps=0, replay_writes=0,
                wall_seconds=time.perf_counter()-started))
            passed.append(label)
            print("PASS", label, flush=True)
        except Exception as exc:
            trace = traceback.format_exc()
            shared.write(path / "failure.json", dict(traceback=trace))
            failed.append(dict(identity=label, traceback=trace))
            print("FAIL", label, repr(exc), flush=True)
    status = "PASS" if len(passed) == len(items) and not failed else "PARTIAL"
    shared.finish(output, dict(status=status, completed=passed, failed=failed,
        expected=len(items), evaluation_seeds=task.seeds, mode=args.mode))
    print(status, flush=True)
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

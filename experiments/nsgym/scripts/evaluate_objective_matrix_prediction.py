#!/usr/bin/env python3
"""Read-only H=1..3 prediction evaluation for audited objective-matrix models.

The task-specific runners remain unchanged because their source hashes are part of
the completed training and audit records. This file shares prediction mathematics
while using each task's validated checkpoint, snapshot, and held-out bank loaders.
"""

import argparse
import math
from pathlib import Path
import time

import numpy as np


def prediction_mse(model, observations, actions, device, max_horizon=3, batch_size=256):
    """Compare autoregressive model rollouts with fixed-encoder real targets."""
    import torch

    if max_horizon < 1 or batch_size < 1:
        raise ValueError("Positive horizon and batch size required")
    if observations.ndim != 2 or actions.ndim != 2 or len(observations) != len(actions) + 1:
        raise ValueError("Expected one observation more than actions")
    if len(actions) < max_horizon:
        raise ValueError("Held-out sequence shorter than prediction horizon")
    losses = {}
    with torch.inference_mode():
        for horizon in range(1, max_horizon + 1):
            windows = len(actions) - horizon + 1
            total = 0.0
            for start in range(0, windows, batch_size):
                end = min(start + batch_size, windows)
                latent = model.encode(torch.as_tensor(observations[start:end], device=device), None)
                for offset in range(horizon):
                    action = torch.as_tensor(actions[start + offset:end + offset], device=device)
                    latent = model.next(latent, action, None)
                target = model.encode(torch.as_tensor(observations[start + horizon:end + horizon], device=device), None)
                total += float((latent - target).square().mean(-1).sum())
            losses[horizon] = total / windows
            if not math.isfinite(losses[horizon]):
                raise ValueError(f"Nonfinite H={horizon} prediction loss")
    return losses


def checked_bank(path, sha256, observation_shape, action_shape, digest):
    if digest(path) != sha256:
        raise ValueError(f"Held-out bank hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as raw:
        observations = raw["observations"].astype("float32")
        actions = raw["actions"].astype("float32")
    if observations.shape != observation_shape or actions.shape != action_shape:
        raise ValueError(f"Unexpected held-out bank shape: {path}")
    return observations, actions


class HalfCheetah:
    task = "halfcheetah"
    budget = 3000

    def __init__(self, args):
        import run_dynamics_q as runner
        import run_halfcheetah_objective_matrix as objective

        # The historical CLI initializes these module globals before load_agent().
        # This read-only entry point must do the same before restoring models.
        runner.ttt.dependencies()
        self.args, self.runner = args, runner
        self.config, reference_config = objective.configuration(args.config)
        audit_path = args.audit / "audit.json"
        audit = runner.read(audit_path)
        if (audit["status"] != "PASS" or audit["configuration"] != self.config or
                not runner.sources_match(audit["source_hashes"]) or
                audit["checkpoint_sha256"] != runner.ttt.SHA or
                audit["reference"] != str(args.reference.resolve()) or
                len(audit["inventory"]) != 36):
            raise ValueError("HalfCheetah full-matrix audit mismatch")
        self.audit_path = audit_path
        self.items = audit["inventory"]
        self.source_hashes = runner.sources()
        self.digest = runner.digest
        self.baseline = runner.preflight(args, reference_config)
        self.nominal, _ = runner.ttt.load_agent(argparse.Namespace(checkpoint=args.checkpoint, synthetic=False))
        self.nominal.model.requires_grad_(False)
        self.nominal.model.eval()

    def label(self, item):
        return self.runner.name(item)

    def snapshot_hash(self, item):
        return item["snapshot_sha256"]

    def restore(self, item):
        agent, adapter = self.runner.load_final(self.args, self.config, item)
        identity = {key: item[key] for key in
                    ("parameter", "severity", "adaptation_seed", "method", "schedule")}
        return agent, adapter, identity, item["snapshot_sha256"], item["snapshot"]

    def bank(self, item, seed):
        key = (item["parameter"], float(item["severity"]), seed)
        filename = self.baseline["files"][key]
        path = self.args.reference / "frozen" / filename
        sha = self.baseline["hashes"][filename]
        observations, actions = checked_bank(path, sha, (1001, 17), (1000, 6), self.digest)
        return observations, actions, filename, sha, self.baseline["mse"][key]

    def frozen_key(self, item, seed):
        return item["parameter"], float(item["severity"]), seed


class Reacher:
    task = "reacher"
    budget = 10000

    def __init__(self, args):
        import run_reacher_dynamics_q as runner
        import run_reacher_objective_matrix as objective

        if args.runs is None:
            raise ValueError("Reacher requires --runs")
        self.args, self.runner = args, runner
        self.config, self.base = objective.contract(args.config)
        self.selection, _ = runner.inventory(args, self.config, self.base, require_model=True)
        audit_path = args.audit / "completion.json"
        audit = runner.r.read(audit_path)
        if (audit["status"] != "PASS" or audit["streams"] != 72 or
                audit["checkpoint_sha256"] != self.selection["model_sha256"] or
                not runner.sources_match(audit["source_hashes"])):
            raise ValueError("Reacher full-matrix audit mismatch")
        self.audit_path = audit_path
        args.family = args.severity = args.seed = None
        self.items = runner.completed_items(args, self.config)
        if len(self.items) != 72:
            raise ValueError("Reacher requires all 72 audited streams")
        inventory = runner.r.csvread(args.audit / "inventory.csv")
        audited = {(row["family"], float(row["severity"]), int(row["adaptation_seed"])):
                   row["snapshot_sha256"] for row in inventory}
        expected_audit = {(item["family"], float(item["severity"]), item["adaptation_seed"]):
                          self.snapshot_hash(item) for item in self.items}
        if len(inventory) != 72 or audited != expected_audit:
            raise ValueError("Reacher audit inventory/snapshot mismatch")
        self.source_hashes = runner.sources()
        self.digest = runner.r.sha
        self.nominal, _ = runner.r.load(self.selection["checkpoint"], self.base)
        self.nominal.model.requires_grad_(False)
        self.nominal.model.eval()

        self.banks = {}
        for record in runner.r.csvread(args.reference / "frozen-home-01" / "reacher_frozen_severity.csv"):
            key = (record["family"], float(record["severity"]), int(record["seed"]))
            if key in self.banks:
                raise ValueError(f"Duplicate Reacher held-out bank: {key}")
            self.banks[key] = record
        expected = {(item["family"], float(item["severity"]), seed)
                    for item in self.items for seed in self.config["evaluation_seeds"]}
        if set(self.banks) != expected:
            raise ValueError("Reacher held-out bank coverage mismatch")

    def label(self, item):
        return self.runner.label(item)

    def snapshot_hash(self, item):
        done = self.runner.r.read(self.args.runs / self.label(item) / "completion.json")
        return done["snapshot_sha256"]

    def restore(self, item):
        agent, adapter, done = self.runner.restore(
            self.selection, self.base, self.config, self.args.runs / self.label(item))
        snapshot = self.args.runs / self.label(item) / Path(done["snapshot"]).name
        return agent, adapter, item, done["snapshot_sha256"], snapshot

    def bank(self, item, seed):
        record = self.banks[(item["family"], float(item["severity"]), seed)]
        filename = record["data_file"]
        path = self.args.reference / "frozen-home-01" / filename
        sha = record["data_sha256"]
        observations, actions = checked_bank(path, sha, (51, 10), (50, 2), self.digest)
        return observations, actions, filename, sha, float(record["latent_mse"])

    def frozen_key(self, item, seed):
        return item["family"], float(item["severity"]), seed


def evaluate_item(task, item, frozen_cache):
    from training_support import tree_hash

    agent, adapter, identity, snapshot_sha, snapshot = task.restore(item)
    before_model = tree_hash(agent.model.state_dict())
    before_aux = tree_hash(task.runner.shared.ttt.aux_state(agent) if task.task == "reacher"
                           else task.runner.ttt.aux_state(agent))
    before_replay = len(adapter.replay)
    rows = []
    with adapter.held_out():
        for seed in task.config["evaluation_seeds"]:
            observations, actions, filename, sha, recorded_frozen_h1 = task.bank(item, seed)
            key = task.frozen_key(item, seed)
            if key not in frozen_cache:
                frozen_cache[key] = prediction_mse(
                    task.nominal.model, observations, actions, task.nominal.device)
            frozen = frozen_cache[key]
            adapted = prediction_mse(agent.model, observations, actions, agent.device)
            rows.append(dict(task=task.task, **identity, evaluation_seed=seed,
                adaptation_transitions=task.budget, bank_file=filename, bank_sha256=sha,
                h1_windows=len(actions), h2_windows=len(actions)-1, h3_windows=len(actions)-2,
                h1_mse=adapted[1], h2_mse=adapted[2], h3_mse=adapted[3],
                h3_mean_mse=sum(adapted.values()) / 3,
                frozen_h1_mse=frozen[1], frozen_h2_mse=frozen[2], frozen_h3_mse=frozen[3],
                frozen_h3_mean_mse=sum(frozen.values()) / 3,
                recorded_frozen_h1_mse=recorded_frozen_h1,
                h1_change=adapted[1]-frozen[1], h3_change=adapted[3]-frozen[3],
                snapshot_sha256=snapshot_sha))
    if tree_hash(agent.model.state_dict()) != before_model or len(adapter.replay) != before_replay:
        raise ValueError("Evaluation changed model or replay")
    after_aux = tree_hash(task.runner.shared.ttt.aux_state(agent) if task.task == "reacher"
                          else task.runner.ttt.aux_state(agent))
    if after_aux != before_aux or task.digest(snapshot) != snapshot_sha:
        raise ValueError("Evaluation changed optimizer or snapshot")
    return rows, snapshot_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("halfcheetah", "reacher"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--ttt-runs", type=Path, help="HalfCheetah baseline TTT runs")
    parser.add_argument("--selection", type=Path, help="Reacher nominal checkpoint selection")
    parser.add_argument("--runs", type=Path, help="Reacher completed adaptation runs")
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, help="Evaluate the first N streams in a separate output")
    args = parser.parse_args()
    if args.task == "halfcheetah" and args.ttt_runs is None:
        parser.error("HalfCheetah requires --ttt-runs")
    if args.task == "reacher" and args.selection is None:
        parser.error("Reacher requires --selection")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    from run_full_joint_rl import gpu_status
    gpu = gpu_status(args.gpu, 8192, args.allow_shared_gpu)
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    task = HalfCheetah(args) if args.task == "halfcheetah" else Reacher(args)
    items = task.items[:args.limit] if args.limit else task.items
    if not items:
        raise ValueError("No audited streams selected")

    import run_dynamics_q as shared
    source_hashes = dict(task.source_hashes)
    source_hashes[str(Path(__file__).resolve().relative_to(shared.ttt.ROOT))] = task.digest(__file__)
    manifest = dict(task=task.task, mode="autoregressive_prediction_h1_h3",
        audit_sha256=task.digest(task.audit_path), checkpoint_sha256=(shared.ttt.SHA if task.task == "halfcheetah"
        else task.selection["model_sha256"]), configuration=task.config,
        evaluation_seeds=task.config["evaluation_seeds"], source_hashes=source_hashes,
        identities=[task.label(item) for item in items], horizons=[1, 2, 3],
        target_encoder="frozen_nominal_encoder", bank="heldout_real_transition_sequences",
        adaptation_transitions=task.budget)
    output = shared.open_stage(args.output, manifest, args.resume)
    frozen_cache = {}
    passed, failed = [], []
    for item in items:
        label = task.label(item)
        path, skip = shared.destination(output, label)
        if skip:
            done = shared.read(path / "completion.json")
            csv = path / "prediction_horizons.csv"
            if (done["snapshot_sha256"] != task.snapshot_hash(item) or
                    done["csv_sha256"] != task.digest(csv) or done["rows"] != 20):
                raise ValueError(f"Completed result integrity mismatch: {label}")
            passed.append(label)
            print("SKIP", label, flush=True)
            continue
        started = time.perf_counter()
        try:
            rows, snapshot_sha = evaluate_item(task, item, frozen_cache)
            if len(rows) != 20:
                raise ValueError(f"Expected 20 held-out seeds: {label}")
            csv = path / "prediction_horizons.csv"
            shared.table(csv, rows)
            shared.write(path / "completion.json", dict(status="PASS", rows=20,
                snapshot_sha256=snapshot_sha, csv_sha256=task.digest(csv),
                optimizer_steps=0, replay_writes=0, wall_seconds=time.perf_counter() - started))
            passed.append(label)
            print("PASS", label, flush=True)
        except Exception as exc:
            shared.write(path / "failure.json", dict(error=repr(exc)))
            failed.append(dict(identity=label, error=repr(exc)))
            print("FAIL", label, repr(exc), flush=True)
    status = "PASS" if len(passed) == len(items) and not failed else "PARTIAL"
    shared.finish(output, dict(status=status, completed=passed, failed=failed,
                               expected=len(items), mode="autoregressive_prediction_h1_h3"))
    print(status, flush=True)
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

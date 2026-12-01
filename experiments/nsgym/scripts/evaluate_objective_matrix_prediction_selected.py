#!/usr/bin/env python3
"""Read-only H=1..3 prediction with a selected held-out seed count.

Keeps the running full-seed evaluator unchanged. The same audited task loaders,
held-out banks, and autoregressive prediction math are reused from that file.
"""

import argparse
import csv
from pathlib import Path
import time
import traceback

def selected_seeds(config, count):
    available = config["evaluation_seeds"]
    if not available or len(set(available)) != len(available):
        raise ValueError("Invalid configured evaluation seeds")
    if type(count) is not int or not 1 <= count <= len(available):
        raise ValueError(f"Evaluation seed count must be between 1 and {len(available)}")
    return list(available[:count])


def auxiliary_hash(task, agent):
    from training_support import tree_hash

    aux = task.runner.shared.ttt.aux_state(agent) if task.task == "reacher" else task.runner.ttt.aux_state(agent)
    return tree_hash(aux)


def evaluate_item(task, item, seeds, frozen_cache, prediction_mse):
    from training_support import tree_hash

    agent, adapter, identity, snapshot_sha, snapshot = task.restore(item)
    before_model = tree_hash(agent.model.state_dict())
    before_aux = auxiliary_hash(task, agent)
    before_replay = len(adapter.replay)
    rows = []
    with adapter.held_out():
        for seed in seeds:
            observations, actions, filename, sha, recorded_frozen_h1 = task.bank(item, seed)
            key = task.frozen_key(item, seed)
            if key not in frozen_cache:
                frozen_cache[key] = prediction_mse(
                    task.nominal.model, observations, actions, task.nominal.device)
            frozen = frozen_cache[key]
            adapted = prediction_mse(agent.model, observations, actions, agent.device)
            rows.append(dict(task=task.task, **identity, evaluation_seed=seed,
                evaluation_seed_count=len(seeds), adaptation_transitions=task.budget,
                bank_file=filename, bank_sha256=sha,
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
    if auxiliary_hash(task, agent) != before_aux or task.digest(snapshot) != snapshot_sha:
        raise ValueError("Evaluation changed optimizer or snapshot")
    return rows, snapshot_sha


def verify_completed(path, snapshot_sha, seeds, digest):
    import run_dynamics_q as shared

    done = shared.read(path / "completion.json")
    data = path / "prediction_horizons.csv"
    if (done["status"] != "PASS" or done["rows"] != len(seeds) or
            done["snapshot_sha256"] != snapshot_sha or
            done["csv_sha256"] != digest(data) or
            done["optimizer_steps"] != 0 or done["replay_writes"] != 0):
        raise ValueError(f"Completed prediction result integrity mismatch: {path}")
    with data.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(seeds) or [int(row["evaluation_seed"]) for row in rows] != seeds:
        raise ValueError(f"Completed prediction result seed mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("halfcheetah", "reacher"), required=True)
    parser.add_argument("--evaluation-seed-count", type=int, required=True)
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
    if args.task == "halfcheetah" and args.ttt_runs is None:
        parser.error("HalfCheetah requires --ttt-runs")
    if args.task == "reacher" and (args.selection is None or args.runs is None):
        parser.error("Reacher requires --selection and --runs")

    from run_full_joint_rl import gpu_status
    import evaluate_objective_matrix_prediction as original
    import os
    gpu = gpu_status(args.gpu, 8192, args.allow_shared_gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    task = original.HalfCheetah(args) if args.task == "halfcheetah" else original.Reacher(args)
    seeds = selected_seeds(task.config, args.evaluation_seed_count)
    items = task.items[:args.limit] if args.limit else task.items

    import run_dynamics_q as shared
    source_hashes = dict(task.source_hashes)
    for path in (Path(original.__file__).resolve(), Path(__file__).resolve()):
        source_hashes[str(path.relative_to(shared.ttt.ROOT))] = task.digest(path)
    manifest = dict(task=task.task, mode="autoregressive_prediction_h1_h3",
        audit_sha256=task.digest(task.audit_path), checkpoint_sha256=(shared.ttt.SHA if task.task == "halfcheetah"
        else task.selection["model_sha256"]), configuration=task.config,
        evaluation_seeds=seeds, evaluation_seed_selection="first_n_configured",
        complete_protocol=(len(seeds) == len(task.config["evaluation_seeds"])),
        source_hashes=source_hashes, identities=[task.label(item) for item in items],
        horizons=[1, 2, 3], target_encoder="frozen_nominal_encoder",
        bank="heldout_real_transition_sequences", adaptation_transitions=task.budget)
    output = shared.open_stage(args.output, manifest, args.resume)
    frozen_cache = {}
    passed, failed = [], []
    for item in items:
        label = task.label(item)
        path, skip = shared.destination(output, label)
        if skip:
            verify_completed(path, task.snapshot_hash(item), seeds, task.digest)
            passed.append(label)
            print("SKIP", label, flush=True)
            continue
        started = time.perf_counter()
        try:
            rows, snapshot_sha = evaluate_item(task, item, seeds, frozen_cache, original.prediction_mse)
            if len(rows) != len(seeds):
                raise ValueError(f"Missing held-out predictions: {label}")
            csv_path = path / "prediction_horizons.csv"
            shared.table(csv_path, rows)
            shared.write(path / "completion.json", dict(status="PASS", rows=len(rows),
                evaluation_seeds=seeds, snapshot_sha256=snapshot_sha,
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
        expected=len(items), evaluation_seeds=seeds, mode="autoregressive_prediction_h1_h3"))
    print(status, flush=True)
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

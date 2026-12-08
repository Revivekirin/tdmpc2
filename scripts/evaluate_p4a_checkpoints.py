#!/usr/bin/env python3
"""Incrementally evaluate completed P3 snapshots; never read an active model."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from research.dynamics_shift import p4a_evaluation as core
from research.dynamics_shift.evaluation_aggregation import (
    paired_method_differences, summarize_control, summarize_prediction)
from research.dynamics_shift.coverage_plot import render_control_summary


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def result_path(output, job):
    return output / "raw" / job["metric"] / (job["job_id"] + ".json")


def pending_groups(jobs):
    """Group adjacent fixed-bank trajectories sharing a checkpoint and condition."""
    index = 0
    while index < len(jobs):
        first = jobs[index]
        if first["metric"] != "prediction":
            yield [first]
            index += 1
            continue
        key = (first["checkpoint_path"], first["checkpoint_id"],
               json.dumps(first["environment"], sort_keys=True), first["bank_dir"])
        end = index + 1
        while end < len(jobs) and jobs[end]["metric"] == "prediction" and (
                jobs[end]["checkpoint_path"], jobs[end]["checkpoint_id"],
                json.dumps(jobs[end]["environment"], sort_keys=True),
                jobs[end]["bank_dir"]) == key:
            end += 1
        yield jobs[index:end]
        index = end


def valid_result(path, job):
    try:
        row = core.read(path)
        return (row.get("job_id") == job["job_id"] and
                row.get("checkpoint_id") == job["checkpoint_id"] and
                (job["metric"] != "control" or (
                    row.get("evaluation_environment") == job["environment"] and
                    row.get("evaluation_seed") == job["evaluation_seed"])) and
                (job["metric"] != "prediction" or row.get("bank_sha256") == job["bank_sha256"]))
    except (OSError, ValueError, TypeError):
        return False


def gpu_available(index, minimum_mib, maximum_util):
    result = subprocess.check_output(["nvidia-smi", f"--id={index}",
        "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    free, utilization = [int(part.strip()) for part in result.split(",")]
    return free >= minimum_mib and utilization <= maximum_util, free, utilization


def existing_index(directories, nominal_sha):
    """Index exact prior control/prediction jobs for immutable raw-result reuse."""
    result = {}
    for parent in directories:
        for plan_path in parent.rglob("evaluation_plan.json"):
            folder = plan_path.parent
            try:
                manifest = core.read(folder / "manifest.json")
                protocol = core.read(folder / "evaluation_protocol.json")
                plan = core.read(plan_path)
                statuses = core.read(folder / "execution_status.json")
                if manifest.get("nominal_checkpoint_sha256") != nominal_sha:
                    continue
                evaluation = protocol["evaluation"]
                if (evaluation.get("episode_horizon") != core.HORIZON or
                    evaluation.get("discount") != core.DISCOUNT or
                    evaluation.get("deterministic") is not True):
                    continue
            except (OSError, KeyError, ValueError, TypeError):
                continue
            for old in plan["jobs"]:
                if old["metric"] not in ("control", "prediction") or (
                        statuses.get(old["job_id"], {}).get("status") != "PASS"):
                    continue
                if old["metric"] == "prediction" and (
                        protocol.get("prediction", {}).get("horizons", [1, 3]) != [1, 3] or
                        protocol.get("prediction", {}).get("start_stride", 100) != 100):
                    continue
                source = Path(old["checkpoint_path"])
                raw = folder / "raw" / old["metric"] / (old["job_id"] + ".json")
                if not source.is_file() or not raw.is_file():
                    continue
                try:
                    snapshot_sha = core.file_sha(source)
                except OSError:
                    continue
                key = (snapshot_sha, old["metric"], core.digest(old["environment"]),
                       old["evaluation_seed"], old.get("bank_sha256"))
                result.setdefault(key, raw)
    return result


def reused_result(job, index):
    key = (job["snapshot_sha256"], job["metric"], core.digest(job["environment"]),
           job["evaluation_seed"], job.get("bank_sha256"))
    source = index.get(key)
    if source is None:
        return None
    original = core.read(source)
    if original.get("evaluation_environment") != job["environment"] and job["metric"] == "control":
        return None
    if job["metric"] == "prediction" and original.get("bank_sha256") != job["bank_sha256"]:
        return None
    return dict(original, job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                reused_from=str(source), reused_from_sha256=core.file_sha(source))


def online_rows(p3root, queue, nominal_sha):
    for task in queue["tasks"]:
        child = core.child_path(p3root, queue, task)
        if core.completed_child(child, task, nominal_sha) is None:
            continue
        source = child / ("environment_steps.jsonl" if task["method"].startswith("D1-")
                          else "training.jsonl")
        with source.open() as stream:
            for line in stream:
                item = json.loads(line)
                yield dict(experiment=task["experiment"], method=task["method"],
                    radius=task["radius"], parameter=task["parameter"],
                    severity=task["severity"], adaptation_seed=task["seed"],
                    environment_steps=item.get("adaptation_steps", item.get("global_step")),
                    optimizer_steps=item.get("gradient_updates", item.get("dynamics_steps")),
                    reward=float(item["reward"]), source=str(source))


def write_online(output, p3root, queue, nominal_sha):
    path = output / "tables/online_reward.csv"
    curve_path = output / "tables/online_reward_curve.csv"
    if path.is_file() and curve_path.is_file() and (
            p3root / "queue_completion.json").is_file() and (
            core.read(p3root / "queue_completion.json").get("status") == "PASS"):
        with curve_path.open(newline="") as stream:
            return [dict(row, radius=float(row["radius"]), severity=float(row["severity"]),
                         environment_steps=int(row["environment_steps"]),
                         optimizer_steps=int(row["optimizer_steps"]),
                         mean_reward=float(row["mean_reward"]), seed_count=int(row["seed_count"]))
                    for row in csv.DictReader(stream)]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    fields = ("experiment", "method", "radius", "parameter", "severity", "adaptation_seed",
              "environment_steps", "optimizer_steps", "reward", "source")
    bins = defaultdict(list)
    bin_optimizer = {}
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in online_rows(p3root, queue, nominal_sha):
            writer.writerow(row)
            if row["environment_steps"] is not None:
                endpoint = ((row["environment_steps"] - 1) // 100 + 1) * 100
                key = (row["experiment"], row["method"], row["radius"], row["parameter"],
                       row["severity"], row["adaptation_seed"], endpoint)
                bins[key].append(row["reward"])
                bin_optimizer[key] = row["optimizer_steps"]
    temporary.replace(path)
    by_condition = defaultdict(list)
    optimizer_by_condition = defaultdict(list)
    for key, values in bins.items():
        by_condition[key[:5] + key[6:]].append(mean(values))
        optimizer_by_condition[key[:5] + key[6:]].append(bin_optimizer[key])
    points = [dict(experiment=key[0], method=key[1], radius=key[2], parameter=key[3],
                   severity=key[4], environment_steps=key[5],
                   optimizer_steps=round(mean(optimizer_by_condition[key])),
                   mean_reward=mean(values), seed_count=len(values))
              for key, values in sorted(by_condition.items(), key=str)]
    write_csv(curve_path, points)
    return points


def aggregate(output, p3root, queue, nominal_sha, jobs, monitor):
    control = core.control_records(jobs, output / "raw")
    prediction = core.prediction_records(jobs, output / "raw", monitor)
    write_csv(output / "tables/control_metrics.csv", control)
    summary = summarize_control(control)
    write_csv(output / "tables/control_summary.csv", summary)
    write_csv(output / "tables/final_control.csv",
              [row for row in summary if row["environment_steps"] == 10000])
    prediction_for_summary = [dict(
        comparison_group=f'{row["experiment"]}/{row["parameter"]}-k{row["severity"]:g}/{row["subset"]}',
        method=row["method"] + (f'-r{row["radius"]:g}' if row["experiment"] == "e4-sam-radius" else ""),
        shift_parameter=row["parameter"], shift_value=row["severity"],
        environment_steps=row["environment_steps"], optimizer_steps=row["optimizer_steps"],
        bank_condition=row["bank_condition"], horizon=row["horizon"],
        adaptation_seed=row["adaptation_seed"], latent_mse=row["mean_latent_mse"])
        for row in prediction]
    write_csv(output / "tables/prediction_metrics.csv", prediction)
    prediction_summary = summarize_prediction(prediction_for_summary)
    write_csv(output / "tables/prediction_summary.csv", prediction_summary)
    paired = []
    for first, second in (("D1-Adam", "D1-SAM"), ("DQ1-Adam", "DQ1-SAM"),
                          ("DH-Adam", "DH-SAM"), ("DQH-Adam", "DQH-SAM"),
                          ("D1-Adam", "DH-Adam"), ("DQ1-Adam", "DQH-Adam")):
        paired.extend(paired_method_differences(
            [row for row in control if row["experiment"] in ("e2-shifted", "e3-nominal")],
            first, second))
    write_csv(output / "tables/paired_comparisons.csv", paired)
    online = write_online(output, p3root, queue, nominal_sha)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)

    def plot(rows, stem, title, y_label="Mean episode return", x="environment_steps",
             x_label="Environment steps", zero=False):
        if rows:
            render_control_summary(rows, figures, title=title, y_label=y_label,
                                   stem_prefix=stem, x_field=x, x_label=x_label, y_min_zero=zero)

    prepared = [dict(row, evaluation_environment=(row["comparison_group"] + " / " +
                 row["evaluation_environment"])) for row in summary]
    plot([r for r in prepared if r["comparison_group"].startswith("e2-shifted/")],
         "eight-method-", "Eight methods: held-out return")
    plot([r for r in prepared if r["comparison_group"].startswith("e2-shifted/")],
         "optimizer-return-", "Held-out return by optimizer updates", x="optimizer_steps",
         x_label="Dynamics optimizer steps")
    plot([r for r in prepared if r["method"] in ("D1-Adam", "D1-SAM", "DQ1-Adam", "DQ1-SAM")],
         "adam-sam-", "Adam and SAM comparison")
    plot([r for r in prepared if r["method"] in ("D1-Adam", "DH-Adam", "D1-SAM", "DH-SAM",
                                                  "DQ1-Adam", "DQH-Adam", "DQ1-SAM", "DQH-SAM")],
         "one-multistep-", "One-step and multi-step comparison")
    plot([r for r in prepared if r["comparison_group"].startswith("e3-nominal/")],
         "nominal-retention-", "Nominal retention and representative shifts")
    radius_rows = [r for r in prepared if r["comparison_group"].startswith("e4-sam-radius/")]
    for row in prepared:
        if (row["comparison_group"].startswith("e2-shifted/") and
            row["method"] in ("D1-Adam", "D1-SAM") and
            (row["shift_parameter"], row["shift_value"]) in
                (("torso_mass", 1.5), ("bthigh_damping", 0.5))):
            group = row["comparison_group"].replace("e2-shifted/", "e4-sam-radius/", 1)
            radius_rows.append(dict(row, comparison_group=group,
                evaluation_environment=row["evaluation_environment"].replace(
                    "e2-shifted/", "e4-sam-radius/", 1),
                method="D1-SAM-r0.01" if row["method"] == "D1-SAM" else "D1-Adam"))
    plot(radius_rows, "sam-radius-", "SAM training radius comparison")
    pred_points = [dict(row, evaluation_environment=row["comparison_group"] + " / " +
                   row["bank_condition"] + f' / H{row["horizon"]}',
                   mean_return=row["mean_latent_mse"]) for row in prediction_summary]
    plot(pred_points, "prediction-environment-", "Prediction MSE by environment steps",
         "Mean latent MSE", zero=True)
    plot(pred_points, "prediction-optimizer-", "Prediction MSE by optimizer steps",
         "Mean latent MSE", x="optimizer_steps", x_label="Dynamics optimizer steps", zero=True)
    reward_points = [dict(row,
        method=row["method"] + (f'-r{row["radius"]:g}' if row["experiment"] == "e4-sam-radius" else ""),
        evaluation_environment=f'{row["experiment"]}/{row["parameter"]}-k{row["severity"]:g}',
        mean_return=row["mean_reward"]) for row in online]
    plot(reward_points, "online-reward-", "Online reward", "Reward")
    plot(reward_points, "online-reward-optimizer-", "Online reward by optimizer steps",
         "Reward", x="optimizer_steps", x_label="Dynamics optimizer steps")
    return dict(control_rows=len(control), prediction_rows=len(prediction),
                online_rows_path=str(output / "tables/online_reward.csv"),
                figure_count=len(list(figures.glob("*.svg"))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "status", "aggregate"))
    p.add_argument("--p3-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--nominal-checkpoint", type=Path)
    p.add_argument("--nominal-bank", type=Path)
    p.add_argument("--shifted-bank", type=Path)
    p.add_argument("--reuse-from", type=Path, action="append", default=[])
    p.add_argument("--gpu", type=int, default=2)
    p.add_argument("--min-free-mib", type=int, default=70000)
    p.add_argument("--max-util", type=int, default=90)
    p.add_argument("--poll-seconds", type=int, default=120)
    p.add_argument("--max-jobs-per-pass", type=int, default=12)
    p.add_argument("--aggregate-every", type=int, default=120)
    p.add_argument("--stop-after-final-control", action="store_true")
    p.add_argument("--max-failures", type=int, default=3)
    p.add_argument("--verbose-status", action="store_true")
    args = p.parse_args()
    if (args.max_jobs_per_pass < 1 or args.poll_seconds < 1 or
            args.max_failures < 1 or args.aggregate_every < 1):
        p.error("Job and polling budgets must be positive")
    output = args.output_dir.resolve()
    if args.action == "status":
        state = core.read(output / "state.json")
        if not args.verbose_status:
            state["waiting_reasons"] = dict(Counter(
                row["reason"] for row in state.pop("waiting_checkpoints", [])))
            state["frozen_baseline_unavailable_count"] = len(
                state.pop("frozen_baseline_unavailable", []))
        print(json.dumps(state, indent=2))
        return
    p3root = args.p3_root.resolve(strict=True)
    queue_path = p3root / "queue.json"
    queue = core.read(queue_path)
    if len(queue["tasks"]) != 288:
        p.error("Expected the immutable 288-run P3 queue")
    nominal = args.nominal_checkpoint or ROOT / "results/nsgym/tdmpc2-nominal-750k/checkpoint-000750000"
    nominal_bank = args.nominal_bank or ROOT / "results/nsgym/physical-reference-750k/bank"
    shifted_bank = args.shifted_bank or ROOT / "results/nsgym/physical-reference-750k/nonstationary-fixed"
    nominal = nominal.resolve(strict=True)
    nominal_bank = nominal_bank.resolve(strict=True)
    shifted_bank = shifted_bank.resolve(strict=True)
    nominal_model = nominal / "model.pt"
    nominal_sha = core.file_sha(nominal_model)
    if nominal_sha != queue["nominal_sha256"]:
        p.error("P3 nominal checkpoint SHA differs")
    from research.dynamics_shift.evaluation_bank import bank_provenance
    for bank in (nominal_bank, shifted_bank):
        if bank_provenance(bank)["expected_checkpoint_sha256"] != nominal_sha:
            p.error(f"Prediction bank nominal checkpoint differs: {bank}")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True):
        p.error("P4-A requires a clean, fixed evaluation revision")
    fixed = dict(schema_version=1, p3_queue_sha256=core.file_sha(queue_path),
                 p3_revision=queue["revision"], evaluation_revision=revision,
                 nominal_sha256=nominal_sha, nominal_checkpoint=str(nominal),
                 nominal_bank=str(nominal_bank), shifted_bank=str(shifted_bank),
                 heldout_seeds=list(core.EVAL_SEEDS), milestones=list(core.BUDGETS),
                 control_scope="final_all_representative_intermediate_v1",
                 prediction_batch="checkpoint_condition_all_trajectories_v1",
                 horizon=core.HORIZON, discount=core.DISCOUNT,
                 reuse_from=[str(path.resolve()) for path in args.reuse_from])
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        if core.read(manifest) != fixed:
            p.error("Evaluation manifest changed; use a new output directory")
    else:
        atomic_json(manifest, fixed)
    if args.action == "aggregate":
        jobs, waiting, monitor = core.evaluation_jobs(p3root, queue, nominal_sha, nominal_bank, shifted_bank)
        jobs = core.frozen_jobs(queue, nominal_model, nominal_sha) + jobs
        print(json.dumps(aggregate(output, p3root, queue, nominal_sha, jobs, monitor), indent=2))
        return
    lock = (output / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error("Another P4-A evaluator is running")
    lock.write(str(os.getpid()) + "\n")
    lock.flush()
    reuse = existing_index(args.reuse_from, nominal_sha)
    failures = {}
    last_monitor_count = -1
    last_aggregate_completed = 0
    completed_queue = ((p3root / "queue_completion.json").is_file() and
                       core.read(p3root / "queue_completion.json").get("status") == "PASS")
    cached_catalog = None
    launcher_started = time.time()
    completed_at_start = None
    while True:
        if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() != revision:
            raise RuntimeError("Evaluation revision changed during execution")
        if cached_catalog is None:
            jobs, waiting, monitor = core.evaluation_jobs(
                p3root, queue, nominal_sha, nominal_bank, shifted_bank)
            jobs = core.frozen_jobs(queue, nominal_model, nominal_sha) + jobs
            if completed_queue:
                cached_catalog = jobs, waiting, monitor
        else:
            jobs, waiting, monitor = cached_catalog
        unique = {job["job_id"]: job for job in sorted(jobs, key=core.job_priority)}
        baseline_missing = []
        for job in unique.values():
            if job["experiment"] != "frozen" or valid_result(result_path(output, job), job):
                continue
            prior = reused_result(job, reuse)
            if prior is None:
                baseline_missing.append(job["job_id"])
            else:
                atomic_json(result_path(output, job), prior)
        pending = [job for job in unique.values() if
                   not valid_result(result_path(output, job), job) and
                   job["job_id"] not in failures]
        completed_ids = {job["job_id"] for job in unique.values()
                         if valid_result(result_path(output, job), job)}
        if completed_at_start is None:
            completed_at_start = len(completed_ids)
        state = dict(launcher_pid=os.getpid(), revision=revision, p3_revision=queue["revision"],
                     registered_runs=len(queue["tasks"]), available_jobs=len(unique),
                     completed_jobs=len(completed_ids),
                     control_target=sum(job["metric"] == "control" for job in unique.values()),
                     control_completed=sum(job["metric"] == "control" and job["job_id"] in completed_ids
                                           for job in unique.values()),
                     final_control_target=sum(job["metric"] == "control" and
                                              job["environment_steps"] in (0, 10000)
                                              for job in unique.values()),
                     final_control_completed=sum(job["metric"] == "control" and
                                                 job["environment_steps"] in (0, 10000) and
                                                 job["job_id"] in completed_ids
                                                 for job in unique.values()),
                     prediction_target=sum(job["metric"] == "prediction" for job in unique.values()),
                     prediction_completed=sum(job["metric"] == "prediction" and
                                              job["job_id"] in completed_ids
                                              for job in unique.values()),
                     completed_at_start=completed_at_start,
                     launcher_started_at=launcher_started,
                     waiting_runs=len({row["run_id"] for row in waiting}),
                     waiting_checkpoints=waiting, pending_jobs=len(pending), failures=failures,
                     frozen_baseline_unavailable=baseline_missing,
                     output_dir=str(output), updated_at=time.time())
        atomic_json(output / "state.json", state)
        available_snapshots = sorted({(job["run_id"], job["environment_steps"])
                                      for job in jobs if job["experiment"] != "frozen"})
        write_csv(output / "tables/checkpoint_coverage.csv", waiting + [dict(
            run_id=run_id, environment_steps=budget, reason="AVAILABLE")
            for run_id, budget in available_snapshots])
        write_csv(output / "tables/evaluation_jobs.csv", [dict(
            job_id=job["job_id"], run_id=job["run_id"], metric=job["metric"],
            environment_steps=job["environment_steps"], evaluation_seed=job["evaluation_seed"],
            snapshot_sha256=job["snapshot_sha256"],
            status=("PASS" if valid_result(result_path(output, job), job) else
                    "BASELINE_UNAVAILABLE" if job["job_id"] in baseline_missing else
                    "FAIL" if job["job_id"] in failures else "QUEUED"))
            for job in unique.values()])
        completed_this_pass = 0
        def progress(active=None, wait_gpu=None):
            state["active_job"] = active
            state["waiting_gpu"] = wait_gpu
            state["pending_jobs"] = len(unique) - state["completed_jobs"] - len(
                set(failures) & set(unique))
            state["failures"] = failures
            state["updated_at"] = time.time()
            elapsed = state["updated_at"] - launcher_started
            state["elapsed_seconds"] = elapsed
            state["throughput_jobs_per_hour"] = (
                3600 * (state["completed_jobs"] - completed_at_start) / elapsed
                if elapsed > 0 else 0.0)
            atomic_json(output / "state.json", state)

        def mark_completed(job):
            nonlocal completed_this_pass
            completed_this_pass += 1
            state["completed_jobs"] += 1
            state[job["metric"] + "_completed"] += 1
            if job["metric"] == "control" and job["environment_steps"] in (0, 10000):
                state["final_control_completed"] += 1

        scheduled = ([job for job in pending if job["metric"] == "control" and
                      job["environment_steps"] in (0, 10000)]
                     if args.stop_after_final_control else pending)
        for group in pending_groups(scheduled[:args.max_jobs_per_pass]):
            first = group[0]
            progress(active=dict(job_id=first["job_id"], metric=first["metric"],
                                 run_id=first["run_id"], environment_steps=first["environment_steps"],
                                 batch_size=len(group)))
            remaining = []
            for job in group:
                path = result_path(output, job)
                if path.exists() and not valid_result(path, job):
                    failures[job["job_id"]] = "EXISTING_RAW_IDENTITY_MISMATCH"
                    continue
                prior = reused_result(job, reuse)
                if prior is not None:
                    atomic_json(path, prior)
                    mark_completed(job)
                    print(f'REUSED {job["metric"]} {job["run_id"]} {job["environment_steps"]}', flush=True)
                else:
                    remaining.append(job)
            progress()
            if len(failures) >= args.max_failures:
                raise RuntimeError("P4-A stopped after repeated evaluation failures")
            if not remaining:
                continue
            available, free, utilization = gpu_available(args.gpu, args.min_free_mib, args.max_util)
            if not available:
                print(f'WAIT_GPU gpu={args.gpu} free={free}MiB utilization={utilization}%', flush=True)
                progress(wait_gpu=dict(gpu=args.gpu, free_mib=free, utilization_percent=utilization))
                break
            try:
                job_started = time.perf_counter()
                os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
                import torch
                from research.dynamics_shift.checkpoint_control_runner import (
                    control_job, prediction_job, prediction_jobs_batched)
                if first["metric"] == "control":
                    raw_results = [control_job(remaining[0], nominal, horizon=core.HORIZON,
                                               discount=core.DISCOUNT, deterministic=True)]
                elif len(remaining) == 1:
                    raw_results = [prediction_job(remaining[0], nominal,
                                                  horizons=[1, 3], start_stride=100)]
                else:
                    raw_results = prediction_jobs_batched(remaining, nominal,
                                                           horizons=[1, 3], start_stride=100)
                duration = time.perf_counter() - job_started
                for job, raw in zip(remaining, raw_results):
                    raw["evaluation_batch_runtime_seconds"] = duration
                    raw["evaluation_batch_size"] = len(remaining)
                    atomic_json(result_path(output, job), raw)
                    mark_completed(job)
                    print(f'PASS {job["metric"]} {job["run_id"]} {job["environment_steps"]} '
                          f'gpu={args.gpu} job={job["job_id"]}', flush=True)
                torch.cuda.empty_cache()
            except Exception as exc:
                for job in remaining:
                    if not valid_result(result_path(output, job), job):
                        failures[job["job_id"]] = repr(exc)
                print(f'FAIL {first["metric"]} {first["run_id"]} {exc!r}', flush=True)
            progress()
            if len(failures) >= args.max_failures:
                raise RuntimeError("P4-A stopped after repeated evaluation failures")
        final_stage_done = (args.stop_after_final_control and
                            state["final_control_completed"] == state["final_control_target"])
        if (state["completed_jobs"] - last_aggregate_completed >= args.aggregate_every or
                len(monitor) != last_monitor_count or
                not (output / "tables/control_metrics.csv").exists() or
                final_stage_done or
                (completed_queue and not waiting and not pending[args.max_jobs_per_pass:]
                 and completed_this_pass == len(pending))):
            print(json.dumps(aggregate(output, p3root, queue, nominal_sha, jobs, monitor)), flush=True)
            last_monitor_count = len(monitor)
            last_aggregate_completed = state["completed_jobs"]
        if final_stage_done:
            print(f'P4-A FINAL CONTROL COMPLETE {state["final_control_completed"]}/'
                  f'{state["final_control_target"]} remaining_jobs={state["pending_jobs"]}', flush=True)
            return
        if (p3root / "queue_completion.json").is_file() and (
                core.read(p3root / "queue_completion.json").get("status") == "PASS" and
                not waiting and not pending):
            if failures or baseline_missing:
                print(f'P4-A PARTIAL failures={len(failures)} '
                      f'frozen_baseline_unavailable={len(baseline_missing)}', flush=True)
                raise SystemExit(1)
            print("P4-A EVALUATION COMPLETE", flush=True)
            return
        if not completed_this_pass or not completed_queue:
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()

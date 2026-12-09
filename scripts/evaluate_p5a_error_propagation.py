#!/usr/bin/env python3
"""Evaluate representative P3 latent error propagation on fixed banks."""

from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
sys.path.insert(0, str(ROOT / "scripts"))
from research.dynamics_shift import p4a_evaluation as p4a
from research.dynamics_shift.error_propagation import HORIZONS
from research.dynamics_shift.p5a_selection import propagation_jobs
from research.dynamics_shift.coverage_plot import render_control_summary
from evaluate_p4a_checkpoints import atomic_json, write_csv, gpu_available


def raw_path(output: Path, job: dict) -> Path:
    return output / "raw/error_propagation" / (job["job_id"] + ".json")


def valid_result(path: Path, job: dict, *, stride: int, jacobian_iterations: int) -> bool:
    try:
        row = p4a.read(path)
        return (row["job_id"] == job["job_id"] and
                row["checkpoint_id"] == job["checkpoint_id"] and
                row["bank_sha256"] == job["bank_sha256"] and
                row["horizons"] == list(HORIZONS) and
                row["start_stride"] == stride and
                row["jacobian_iterations"] == jacobian_iterations and
                row["sampled_jacobian_is_global_bound"] is False)
    except (OSError, KeyError, ValueError, TypeError):
        return False


def label(job: dict) -> tuple[str, str]:
    shift = job["training_shift"]
    trained = ("nominal" if shift is None else
               f'{shift["parameter"]}-k{shift["severity"]:g}')
    bank = job["bank_condition"]
    evaluated = ("nominal" if bank["schedule"] == "nominal" else
                 f'{bank["parameter"]}-k{bank["severity"]:g}')
    return trained, evaluated


def aggregate(output: Path, jobs: list[dict], *, stride: int,
              jacobian_iterations: int) -> dict:
    steps, jacobian = [], []
    for job in jobs:
        path = raw_path(output, job)
        if not valid_result(path, job, stride=stride, jacobian_iterations=jacobian_iterations):
            continue
        raw = p4a.read(path)
        trained, evaluated = label(job)
        metadata = dict(job_id=job["job_id"], method=job["method"],
                        adaptation_seed=job["adaptation_seed"],
                        environment_steps=job["environment_steps"],
                        training_condition=trained, bank_condition=evaluated,
                        snapshot_sha256=job["snapshot_sha256"],
                        bank_sha256=job["bank_sha256"], bank_seed=job["bank_seed"])
        steps.extend(dict(metadata, **row) for row in raw["rows"])
        jacobian.extend(dict(metadata, **row) for row in raw["jacobian"])
    write_csv(output / "tables/propagation_steps.csv", steps)
    write_csv(output / "tables/jacobian_metrics.csv", jacobian)

    per_seed = defaultdict(list)
    for row in steps:
        key = (row["training_condition"], row["bank_condition"], row["method"],
               row["environment_steps"], row["horizon"], row["adaptation_seed"])
        per_seed[key].append(row)
    by_group = defaultdict(list)
    names = ("teacher_forced_mse", "rollout_mse", "teacher_forced_l2",
             "rollout_error_l2", "dynamics_induced_l2", "triangle_slack",
             "sampled_k_bound_slack")
    for key, rows in per_seed.items():
        item = {name: mean(float(row[name]) for row in rows) for name in names}
        item["window_count"] = len(rows)
        item["sampled_k_violation_fraction"] = mean(
            float(row["sampled_k_bound_violated"]) for row in rows)
        by_group[key[:-1]].append(item)
    summary = []
    for (trained, evaluated, method, step, horizon), seeds in sorted(by_group.items()):
        item = dict(training_condition=trained, bank_condition=evaluated,
                    method=method, environment_steps=step, horizon=horizon,
                    seed_count=len(seeds),
                    window_count=sum(seed["window_count"] for seed in seeds))
        for name in (*names, "sampled_k_violation_fraction"):
            values = [seed[name] for seed in seeds]
            item[name + "_mean"] = mean(values)
            item[name + "_sd"] = stdev(values) if len(values) > 1 else 0.0
        summary.append(item)
    write_csv(output / "tables/propagation_summary.csv", summary)

    jacobian_by_seed = defaultdict(list)
    for row in jacobian:
        jacobian_by_seed[(row["training_condition"], row["bank_condition"],
                          row["method"], row["environment_steps"],
                          row["adaptation_seed"])].append(row["sampled_jacobian_spectral_norm"])
    jacobian_by_group = defaultdict(list)
    for key, values in jacobian_by_seed.items():
        jacobian_by_group[key[:-1]].append(mean(values))
    jacobian_summary = [dict(training_condition=key[0], bank_condition=key[1],
                             method=key[2], environment_steps=key[3],
                             seed_count=len(values),
                             sampled_jacobian_spectral_norm_mean=mean(values),
                             sampled_jacobian_spectral_norm_sd=(
                                 stdev(values) if len(values) > 1 else 0.0),
                             certified_global_lipschitz=False)
                        for key, values in sorted(jacobian_by_group.items())]
    write_csv(output / "tables/jacobian_summary.csv", jacobian_summary)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for metric, title in (("rollout_mse", "Autoregressive latent MSE"),
                          ("teacher_forced_mse", "Teacher-forced one-step latent MSE")):
        points = [dict(evaluation_environment=(f'{row["training_condition"]} / '
                            f'{row["bank_condition"]} / {row["environment_steps"]} steps'),
                       method=row["method"], horizon=row["horizon"],
                       mean_return=row[metric + "_mean"])
                  for row in summary if row["horizon"] in HORIZONS]
        if points:
            render_control_summary(points, figure_dir, title=title, y_label="Latent MSE",
                                   stem_prefix=metric + "-", x_field="horizon",
                                   x_label="Prediction horizon", y_min_zero=True)
    return dict(completed_jobs=len({row["job_id"] for row in steps}),
                propagation_rows=len(steps), jacobian_rows=len(jacobian),
                figure_count=len(list(figure_dir.glob("*.svg"))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status", "aggregate"))
    parser.add_argument("--p3-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nominal-checkpoint", type=Path)
    parser.add_argument("--nominal-bank", type=Path)
    parser.add_argument("--shifted-bank", type=Path)
    parser.add_argument("--start-stride", type=int, default=100)
    parser.add_argument("--jacobian-iterations", type=int, default=3)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--min-free-mib", type=int, default=10000)
    parser.add_argument("--max-util", type=int, default=90)
    parser.add_argument("--aggregate-every", type=int, default=12)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.action == "status":
        print(json.dumps(p4a.read(output / "state.json"), indent=2))
        return
    if (not args.p3_root or not args.nominal_checkpoint or not args.nominal_bank or
            not args.shifted_bank):
        parser.error("run/aggregate requires P3 root, nominal checkpoint and both banks")
    if args.start_stride < 1 or args.jacobian_iterations < 1 or args.aggregate_every < 1:
        parser.error("Stride and evaluation budgets must be positive")
    p3root = args.p3_root.resolve(strict=True)
    nominal = args.nominal_checkpoint.resolve(strict=True)
    nominal_bank = args.nominal_bank.resolve(strict=True)
    shifted_bank = args.shifted_bank.resolve(strict=True)
    queue_path = p3root / "queue.json"
    queue = p4a.read(queue_path)
    if len(queue["tasks"]) != 288 or p4a.read(p3root / "queue_completion.json")["status"] != "PASS":
        parser.error("P5-A requires the completed immutable 288-run P3 queue")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True):
        parser.error("P5-A requires a clean, fixed evaluation revision")
    fixed = dict(schema_version=1, evaluation_revision=revision,
                 p3_revision=queue["revision"], p3_queue_sha256=p4a.file_sha(queue_path),
                 nominal_checkpoint=str(nominal), nominal_bank=str(nominal_bank),
                 shifted_bank=str(shifted_bank), horizons=list(HORIZONS),
                 start_stride=args.start_stride,
                 jacobian_iterations=args.jacobian_iterations,
                 selection="e2_representative_0_3k_10k_three_seeds_v1",
                 sampled_jacobian_is_global_bound=False)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        if p4a.read(manifest_path) != fixed:
            parser.error("P5-A protocol changed; use a new output directory")
    else:
        atomic_json(manifest_path, fixed)
    if args.action == "run" and not (output / "state.json").is_file():
        atomic_json(output / "state.json", dict(status="INITIALIZING", revision=revision,
                    target_jobs=195, completed_jobs=0, pending_jobs=195,
                    updated_at=time.time(), output_dir=str(output)))
    jobs = propagation_jobs(p3root, queue, nominal, nominal_bank, shifted_bank,
                            start_stride=args.start_stride,
                            jacobian_iterations=args.jacobian_iterations)
    if args.action == "aggregate":
        print(json.dumps(aggregate(output, jobs, stride=args.start_stride,
                                   jacobian_iterations=args.jacobian_iterations)))
        return
    lock = (output / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another P5-A evaluator is running")
    lock.write(str(os.getpid()) + "\n")
    lock.flush()
    from research.dynamics_shift.checkpoint_control_runner import error_propagation_job
    started = time.time()
    completed_at_start = sum(valid_result(raw_path(output, job), job,
                                           stride=args.start_stride,
                                           jacobian_iterations=args.jacobian_iterations)
                             for job in jobs)
    since_aggregate = 0
    for job in jobs:
        if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() != revision:
            raise RuntimeError("Evaluation revision changed during execution")
        completed = sum(valid_result(raw_path(output, item), item,
                                     stride=args.start_stride,
                                     jacobian_iterations=args.jacobian_iterations)
                        for item in jobs)
        elapsed = time.time() - started
        state = dict(launcher_pid=os.getpid(), revision=revision,
                     target_jobs=len(jobs), completed_jobs=completed,
                     pending_jobs=len(jobs) - completed,
                     completed_at_start=completed_at_start,
                     throughput_jobs_per_hour=(3600 * (completed - completed_at_start) / elapsed
                                               if elapsed > 0 else 0.0),
                     active_job=job["job_id"], elapsed_seconds=elapsed,
                     updated_at=time.time(), output_dir=str(output))
        atomic_json(output / "state.json", state)
        path = raw_path(output, job)
        if valid_result(path, job, stride=args.start_stride,
                        jacobian_iterations=args.jacobian_iterations):
            continue
        if path.exists():
            raise RuntimeError(f"Existing P5-A result has incompatible identity: {path}")
        while True:
            available, free, utilization = gpu_available(args.gpu, args.min_free_mib, args.max_util)
            if available:
                break
            state["waiting_gpu"] = dict(gpu=args.gpu, free_mib=free,
                                        utilization_percent=utilization)
            atomic_json(output / "state.json", state)
            print(f'WAIT_GPU gpu={args.gpu} free={free}MiB utilization={utilization}%', flush=True)
            time.sleep(60)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        raw = error_propagation_job(job, nominal,
                                    start_stride=args.start_stride,
                                    jacobian_iterations=args.jacobian_iterations)
        atomic_json(path, raw)
        since_aggregate += 1
        print(f'PASS P5-A {job["method"]} {job["training_shift"]} '
              f'{job["environment_steps"]} {job["bank_condition"]} '
              f'seconds={raw["duration_seconds"]:.2f}', flush=True)
        if since_aggregate >= args.aggregate_every:
            print(json.dumps(aggregate(output, jobs, stride=args.start_stride,
                                       jacobian_iterations=args.jacobian_iterations)), flush=True)
            since_aggregate = 0
    result = aggregate(output, jobs, stride=args.start_stride,
                       jacobian_iterations=args.jacobian_iterations)
    atomic_json(output / "state.json", dict(launcher_pid=os.getpid(), revision=revision,
                target_jobs=len(jobs), completed_jobs=result["completed_jobs"],
                pending_jobs=len(jobs) - result["completed_jobs"], active_job=None,
                elapsed_seconds=time.time() - started, updated_at=time.time(),
                output_dir=str(output), status="PASS"))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

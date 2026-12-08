#!/usr/bin/env python3
"""Evaluate completed representative P3 geometry on fixed NS-Gym banks."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import time
import fcntl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
sys.path.insert(0, str(ROOT / "scripts"))
from research.dynamics_shift import p4a_evaluation as p4a
from research.dynamics_shift.p4b_geometry import geometry_jobs
from research.dynamics_shift.coverage_plot import render_control_summary
from evaluate_p4a_checkpoints import atomic_json, write_csv, gpu_available


def raw_path(output: Path, job: dict) -> Path:
    return output / "raw/geometry" / (job["job_id"] + ".json")


def valid_result(path: Path, job: dict) -> bool:
    try:
        row = p4a.read(path)
        return (row["job_id"] == job["job_id"] and
                row["checkpoint_id"] == job["checkpoint_id"] and
                row["bank_sha256"] == job["bank_sha256"] and
                row["restoration_status"] == "PASS")
    except (OSError, ValueError, KeyError, TypeError):
        return False


def aggregate(output: Path, jobs: list[dict]) -> dict:
    rows = []
    for job in jobs:
        source = raw_path(output, job)
        if not valid_result(source, job):
            continue
        raw = p4a.read(source)
        condition = job["environment"]
        bank_label = ("nominal" if condition.get("schedule") == "nominal" else
                      f'{condition["parameter"]}-k{condition["severity"]:g}')
        training_shift = job["training_shift"]
        trained_label = ("nominal" if training_shift is None else
                         f'{training_shift["parameter"]}-k{training_shift["severity"]:g}')
        for metric in raw["metrics"]:
            rows.append(dict(job_id=job["job_id"], method=job["method"],
                             adaptation_seed=job["adaptation_seed"],
                             training_condition=trained_label, bank_condition=bank_label,
                             snapshot_sha256=job["snapshot_sha256"],
                             bank_sha256=job["bank_sha256"],
                             bank_seed=job["evaluation_seed"],
                             environment_steps=job["environment_steps"],
                             duration_seconds=raw["duration_seconds"], **metric))
    write_csv(output / "tables/geometry_metrics.csv", rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["training_condition"], row["bank_condition"], row["method"],
                 row["radius"])].append(row)
    metric_names = ("base_prediction_loss", "gradient_l2", "parameter_l2",
                    "displacement_from_nominal_l2", "zeroth_order_sharpness_estimate",
                    "first_order_sharpness_estimate", "max_positive_hessian_eigenvalue",
                    "minimum_hessian_eigenvalue", "largest_magnitude_hessian_eigenvalue")
    summary = []
    for (trained, bank, method, radius), group in sorted(grouped.items()):
        item = dict(training_condition=trained, bank_condition=bank, method=method,
                    radius=radius, radius_micro=round(radius * 1_000_000),
                    seed_count=len({row["adaptation_seed"] for row in group}),
                    job_count=len(group))
        for name in metric_names:
            values = [float(row[name]) for row in group]
            item[name + "_mean"] = mean(values)
            item[name + "_sd"] = stdev(values) if len(values) > 1 else 0.0
        summary.append(item)
    write_csv(output / "tables/geometry_summary.csv", summary)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for field, title in (("zeroth_order_sharpness_estimate", "Zeroth-order sharpness"),
                         ("first_order_sharpness_estimate", "First-order sharpness")):
        points = [dict(evaluation_environment=f'{row["training_condition"]} / {row["bank_condition"]}',
                       method=row["method"], radius_micro=row["radius_micro"],
                       mean_return=row[field + "_mean"])
                  for row in summary]
        if points:
            render_control_summary(points, figure_dir, title=title,
                                   y_label=title, stem_prefix=field + "-",
                                   x_field="radius_micro", x_label="Radius × 10⁻⁶", y_min_zero=True)
    return dict(completed_jobs=len({row["job_id"] for row in rows}),
                metric_rows=len(rows), figure_count=len(list(figure_dir.glob("*.svg"))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status", "aggregate"))
    parser.add_argument("--p3-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--nominal-checkpoint", type=Path)
    parser.add_argument("--nominal-bank", type=Path)
    parser.add_argument("--shifted-bank", type=Path)
    parser.add_argument("--radii", type=float, nargs="+", default=[0.0001, 0.001, 0.01])
    parser.add_argument("--directions", type=int, default=4)
    parser.add_argument("--lanczos-iterations", type=int, default=3)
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
    if (not args.radii or any(radius < 0 for radius in args.radii) or
            args.directions < 1 or args.lanczos_iterations < 1 or args.aggregate_every < 1):
        parser.error("Geometry radii and search budgets must be valid")
    p3root = args.p3_root.resolve(strict=True)
    nominal = args.nominal_checkpoint.resolve(strict=True)
    nominal_bank = args.nominal_bank.resolve(strict=True)
    shifted_bank = args.shifted_bank.resolve(strict=True)
    queue_path = p3root / "queue.json"
    queue = p4a.read(queue_path)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True):
        parser.error("P4-B requires a clean, fixed evaluation revision")
    fixed = dict(schema_version=1, evaluation_revision=revision,
                 p3_revision=queue["revision"], p3_queue_sha256=p4a.file_sha(queue_path),
                 nominal_checkpoint=str(nominal), nominal_bank=str(nominal_bank),
                 shifted_bank=str(shifted_bank), radii=args.radii,
                 directions=args.directions, lanczos_iterations=args.lanczos_iterations,
                 selection="e2_representative_10k_three_seeds_nominal_and_shifted_v1")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        if p4a.read(manifest_path) != fixed:
            parser.error("Geometry protocol changed; use a new output directory")
    else:
        atomic_json(manifest_path, fixed)
    if args.action == "run" and not (output / "state.json").is_file():
        atomic_json(output / "state.json", dict(status="INITIALIZING", revision=revision,
                    target_jobs=99, completed_jobs=0, pending_jobs=99,
                    updated_at=time.time(), output_dir=str(output)))
    jobs = geometry_jobs(p3root, queue, nominal, nominal_bank, shifted_bank,
                         radii=args.radii, directions=args.directions,
                         lanczos_iterations=args.lanczos_iterations)
    if args.action == "aggregate":
        print(json.dumps(aggregate(output, jobs)))
        return
    lock = (output / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another P4-B evaluator is running")
    lock.write(str(os.getpid()) + "\n")
    lock.flush()
    from research.dynamics_shift.checkpoint_control_runner import geometry_job
    started = time.time()
    completed_since_aggregate = 0
    for job in jobs:
        if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() != revision:
            raise RuntimeError("Evaluation revision changed during execution")
        completed = sum(valid_result(raw_path(output, item), item) for item in jobs)
        remaining = len(jobs) - completed
        state = dict(launcher_pid=os.getpid(), revision=revision, target_jobs=len(jobs),
                     completed_jobs=completed, pending_jobs=remaining,
                     active_job=job["job_id"], elapsed_seconds=time.time() - started,
                     updated_at=time.time(), output_dir=str(output))
        atomic_json(output / "state.json", state)
        path = raw_path(output, job)
        if valid_result(path, job):
            continue
        if path.exists():
            raise RuntimeError(f"Existing geometry result has incompatible identity: {path}")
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
        raw = geometry_job(job, nominal, radii=args.radii, directions=args.directions,
                           lanczos_iterations=args.lanczos_iterations)
        atomic_json(path, raw)
        completed_since_aggregate += 1
        print(f'PASS geometry {job["method"]} {job["training_shift"]} '
              f'{job["environment"]} seconds={raw["duration_seconds"]:.2f}', flush=True)
        if completed_since_aggregate >= args.aggregate_every:
            print(json.dumps(aggregate(output, jobs)), flush=True)
            completed_since_aggregate = 0
    result = aggregate(output, jobs)
    atomic_json(output / "state.json", dict(launcher_pid=os.getpid(), revision=revision,
                target_jobs=len(jobs), completed_jobs=result["completed_jobs"],
                pending_jobs=len(jobs) - result["completed_jobs"], active_job=None,
                elapsed_seconds=time.time() - started, updated_at=time.time(),
                output_dir=str(output), status="PASS"))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

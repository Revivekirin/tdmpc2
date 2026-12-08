"""Read-only P3 checkpoint selection and P4-A evaluation identities."""

from __future__ import annotations

import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from statistics import mean


BUDGETS = (3000, 5000, 10000)
EVAL_SEEDS = (43000001, 43000002, 43000003)
HORIZON = 1000
DISCOUNT = 0.995
REPRESENTATIVE_SHIFTS = {("torso_mass", 1.5), ("bthigh_damping", 0.5)}


def control_budgets(task):
    """Keep every final control comparison and representative trajectories."""
    if task["experiment"] == "e3-nominal" or (
            task["experiment"] == "e2-shifted" and
            (task["parameter"], task["severity"]) in REPRESENTATIVE_SHIFTS):
        return BUDGETS
    return (10000,)


def job_priority(job):
    """Complete final control before intermediate control and prediction."""
    if job["metric"] == "control":
        priority = 0 if job["environment_steps"] in (0, 10000) else 1
    else:
        priority = 2
    return (priority, job["experiment"], job["parameter"], job["severity"],
            job["method"], job["adaptation_seed"], job["environment_steps"],
            json.dumps(job["environment"], sort_keys=True), job["evaluation_seed"])


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=None)
def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def task_id(task):
    ratio = format(task["severity"], "g").replace(".", "p")
    radius = format(task["radius"], ".8g").replace(".", "p")
    return f'{task["experiment"]}/{task["method"]}/{task["parameter"]}-k{ratio}/r{radius}-seed{task["seed"]}'


def child_name(task):
    label = f'{task["parameter"]}-k{task["severity"]:g}'
    return (f'{label}-decision-seed{task["seed"]}' if task["method"].startswith("D1-") else
            f'{label}-dynamics-q-seed{task["seed"]}')


def child_path(root, queue, task):
    local = root / "runs" / task_id(task) / child_name(task)
    return local if local.is_dir() else Path(queue.get("reused", {}).get(task_id(task), local))


def completed_child(path, task, nominal_sha):
    """Require a completed child before reading any of its snapshots or logs."""
    try:
        manifest, done = read(path / "manifest.json"), read(path / "completion.json")
        identity = manifest["identity"]
        method = "decision" if task["method"].startswith("D1-") else task["method"].split("-")[0].lower()
        expected_schedule = "nominal" if task["experiment"] == "e3-nominal" else "fixed"
        if (done.get("status") != "PASS" or manifest.get("checkpoint_sha256") != nominal_sha or
                identity.get("method") != method or identity.get("schedule") != expected_schedule or
                identity.get("parameter") != task["parameter"] or
                identity.get("severity") != task["severity"] or
                identity.get("adaptation_seed") != task["seed"]):
            return None
        cfg = manifest["configuration"]
        if (cfg.get("predictor_update_strategy") != ("sam_adam" if task["method"].endswith("SAM") else "adam") or
                cfg.get("sam_radius") != task["radius"]):
            return None
        if not (path / "training_prediction.csv").is_file():
            return None
        if task["method"].startswith("D1-"):
            if done["metrics"]["adaptation_transitions"] != 10000:
                return None
        elif done["transitions"] != 10000:
            return None
        return manifest, done
    except (OSError, KeyError, TypeError, ValueError):
        return None


def optimizer_map(path, task):
    source = path / ("environment_steps.jsonl" if task["method"].startswith("D1-") else "training.jsonl")
    result = {}
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row.get("adaptation_steps", row.get("global_step"))
            if step in BUDGETS:
                result[step] = row.get("gradient_updates", row.get("dynamics_steps"))
    return result


def conditions(task):
    nominal = dict(mode="nominal", task="nsgym-halfcheetah")
    shifted = lambda parameter, severity: dict(mode="fixed", task="nsgym-halfcheetah",
                                                parameter=parameter, severity=severity)
    if task["experiment"] == "e3-nominal":
        return [nominal, shifted("torso_mass", 1.5), shifted("bthigh_damping", 0.5)]
    return [nominal, shifted(task["parameter"], task["severity"])]


@lru_cache(maxsize=2)
def verified_bank_index(path):
    from .evaluation_bank import bank_index
    return bank_index(path)


def bank_rows(nominal_bank, shifted_bank, condition):

    bank = nominal_bank if condition["mode"] == "nominal" else shifted_bank
    selected = []
    for item in verified_bank_index(bank):
        physical = item["condition"]
        if condition["mode"] == "nominal":
            match = physical.get("schedule") == "nominal" and physical.get("severity") == 1.0
        else:
            match = (physical.get("schedule") == "fixed" and
                     physical.get("parameter") == condition["parameter"] and
                     physical.get("severity") == condition["severity"])
        if match:
            selected.append((bank, item))
    if not selected:
        raise ValueError(f"No full-bank trajectories for {condition}")
    return selected


def monitor_covers(row, condition):
    bank = json.loads(row["bank_condition"])
    if condition["mode"] == "nominal":
        return row["bank_label"] == "nominal" and bank.get("schedule") == "nominal"
    return (row["bank_label"] == "shifted" and bank.get("schedule") == "fixed" and
            bank.get("parameter") == condition["parameter"] and
            bank.get("severity") == condition["severity"])


def monitor_rows(path, task, budget, snapshot_sha, optimizer_steps):
    source = path / "training_prediction.csv"
    result = []
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["environment_steps"]) != budget:
                continue
            if row["subset"] != "monitor" or int(row["adaptation_seed"]) != task["seed"]:
                raise ValueError(f"Invalid P2 monitor row: {source}")
            result.append(dict(experiment=task["experiment"], method=task["method"],
                radius=task["radius"], parameter=task["parameter"], severity=task["severity"],
                adaptation_seed=task["seed"], environment_steps=budget,
                optimizer_steps=optimizer_steps, snapshot_sha256=snapshot_sha,
                subset="monitor", bank_label=row["bank_label"],
                bank_condition=row["bank_condition"], bank_seed=int(row["bank_seed"]),
                bank_sha256=row["bank_sha256"], horizon=int(row["horizon"]),
                mean_latent_mse=float(row["mean_latent_mse"]),
                start_count=int(row["start_count"]), source=str(source)))
    return result


def evaluation_jobs(root, queue, nominal_sha, nominal_bank, shifted_bank):
    """Return complete-only jobs, waiting reasons, and P2 monitor records."""
    jobs, waiting, monitor = [], [], []
    for task in queue["tasks"]:
        key = task_id(task)
        child = child_path(root, queue, task)
        completed = completed_child(child, task, nominal_sha)
        if completed is None:
            for budget in BUDGETS:
                waiting.append(dict(run_id=key, environment_steps=budget,
                                    reason="WAITING_TRAINING_COMPLETION"))
            continue
        steps = optimizer_map(child, task)
        for budget in BUDGETS:
            snapshot = child / f"snapshot-{budget:07d}.pt"
            if not snapshot.is_file() or budget not in steps:
                waiting.append(dict(run_id=key, environment_steps=budget,
                                    reason="MISSING_COMPLETED_SNAPSHOT_OR_STEP_LOG"))
                continue
            snapshot_sha = file_sha(snapshot)
            if budget == 10000 and not task["method"].startswith("D1-") and (
                    completed[1].get("snapshot_sha256") != snapshot_sha):
                waiting.append(dict(run_id=key, environment_steps=budget,
                                    reason="FINAL_SNAPSHOT_HASH_MISMATCH"))
                continue
            base = dict(run_id=key, experiment=task["experiment"], method=task["method"],
                        radius=task["radius"], parameter=task["parameter"],
                        severity=task["severity"], adaptation_seed=task["seed"],
                        environment_steps=budget, optimizer_steps=steps[budget],
                        checkpoint_path=str(snapshot), snapshot_sha256=snapshot_sha,
                        checkpoint_id=snapshot_sha)
            if budget in control_budgets(task):
                for condition in conditions(task):
                    for seed in EVAL_SEEDS:
                        identity = dict(snapshot_sha256=snapshot_sha, metric="control",
                                        environment=condition, evaluation_seed=seed,
                                        horizon=HORIZON, discount=DISCOUNT, deterministic=True)
                        jobs.append(dict(base, metric="control", environment=condition,
                                         evaluation_seed=seed, job_id=digest(identity)))
            rows = monitor_rows(child, task, budget, snapshot_sha, steps[budget])
            monitor.extend(rows)
            for condition in conditions(task):
                if {row["horizon"] for row in rows if monitor_covers(row, condition)} >= {1, 3}:
                    continue
                for directory, bank in bank_rows(nominal_bank, shifted_bank, condition):
                    identity = dict(snapshot_sha256=snapshot_sha, metric="prediction",
                                    bank_sha256=bank["sha256"], bank_condition=bank["condition"],
                                    horizons=[1, 3], start_stride=100)
                    jobs.append(dict(base, metric="prediction", environment=bank["condition"],
                                     evaluation_seed=bank["seed"], bank_dir=str(directory),
                                     bank_file=bank["file"], bank_sha256=bank["sha256"],
                                     job_id=digest(identity)))
    return jobs, waiting, monitor


def frozen_jobs(queue, nominal_model, nominal_sha):
    """One 0-step nominal policy baseline per observed evaluation condition/seed."""
    conditions_by_key = {}
    for task in queue["tasks"]:
        for condition in conditions(task):
            conditions_by_key[digest(condition)] = condition
    jobs = []
    for condition in conditions_by_key.values():
        for seed in EVAL_SEEDS:
            identity = dict(snapshot_sha256=nominal_sha, metric="control",
                            environment=condition, evaluation_seed=seed,
                            horizon=HORIZON, discount=DISCOUNT, deterministic=True)
            jobs.append(dict(run_id="frozen-750k", experiment="frozen", method="Frozen",
                radius=0.0, parameter=condition.get("parameter", "nominal"),
                severity=condition.get("severity", 1.0), adaptation_seed=0,
                environment_steps=0, optimizer_steps=0,
                checkpoint_path=str(nominal_model), snapshot_sha256=nominal_sha,
                checkpoint_id=nominal_sha, metric="control", environment=condition,
                evaluation_seed=seed, job_id=digest(identity)))
    return jobs


def control_records(jobs, raw_root):
    records = []
    for job in jobs:
        if job["metric"] != "control":
            continue
        path = raw_root / "control" / (job["job_id"] + ".json")
        if not path.is_file():
            continue
        result = read(path)
        if result.get("job_id") != job["job_id"]:
            raise ValueError(f"Control identity mismatch: {path}")
        records.append(dict(job_id=job["job_id"], experiment=job["experiment"],
            comparison_group=f'{job["experiment"]}/{job["parameter"]}-k{job["severity"]:g}',
            method=(job["method"] + (f'-r{job["radius"]:g}'
                    if job["experiment"] == "e4-sam-radius" else "")),
            radius=job["radius"], shift_parameter=job["parameter"],
            shift_value=job["severity"], adaptation_seed=job["adaptation_seed"],
            environment_steps=job["environment_steps"], optimizer_steps=job["optimizer_steps"],
            evaluation_environment=json.dumps(job["environment"], sort_keys=True),
            evaluation_seed=job["evaluation_seed"],
            snapshot_sha256=job["snapshot_sha256"],
            episode_return=result["episode_return"],
            discounted_return=result["discounted_return"],
            episode_length=result["episode_length"]))
    return records


def prediction_records(jobs, raw_root, monitor):
    records = list(monitor)
    for job in jobs:
        if job["metric"] != "prediction":
            continue
        path = raw_root / "prediction" / (job["job_id"] + ".json")
        if not path.is_file():
            continue
        result = read(path)
        if result.get("job_id") != job["job_id"] or result.get("bank_sha256") != job["bank_sha256"]:
            raise ValueError(f"Prediction identity mismatch: {path}")
        by_horizon = {}
        for item in result["metrics"]:
            by_horizon.setdefault(item["horizon"], []).append(float(item["latent_mse"]))
        for horizon, values in by_horizon.items():
            records.append(dict(experiment=job["experiment"], method=job["method"],
                radius=job["radius"], parameter=job["parameter"], severity=job["severity"],
                adaptation_seed=job["adaptation_seed"], environment_steps=job["environment_steps"],
                optimizer_steps=job["optimizer_steps"], snapshot_sha256=job["snapshot_sha256"],
                subset="full_bank", bank_label=("nominal" if job["environment"].get("schedule") == "nominal"
                                                  else "shifted"),
                bank_condition=json.dumps(job["environment"], sort_keys=True),
                bank_seed=job["evaluation_seed"], bank_sha256=job["bank_sha256"],
                horizon=horizon, mean_latent_mse=mean(values), start_count=len(values),
                source=str(path)))
    return records

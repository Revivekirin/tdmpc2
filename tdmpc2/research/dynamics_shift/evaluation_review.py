"""Verify saved checkpoint evaluation jobs without rerunning the simulator."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or not path.stat().st_size:
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def inspect(evaluation_dir: Path, inventory_path: Path) -> dict[str, Any]:
    """Check job identity, raw records, tabular counts, and recorded provenance."""
    root = evaluation_dir.resolve(strict=True)
    inventory_path = inventory_path.resolve(strict=True)
    reference = json.loads((root / "audit_reference.json").read_text())
    if _sha(inventory_path) != reference.get("inventory_sha256"):
        raise ValueError("Audit inventory SHA-256 mismatch")
    inventory = {row["checkpoint_id"]: row for row in json.loads(inventory_path.read_text())}
    plan = json.loads((root / "evaluation_plan.json").read_text())
    protocol = json.loads((root / "evaluation_protocol.json").read_text())
    statuses = json.loads((root / "execution_status.json").read_text())
    jobs = plan["jobs"]
    from .evaluation_plan import digest
    if plan["protocol_sha256"] != digest(protocol):
        raise ValueError("Evaluation protocol SHA-256 mismatch")
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("Duplicate job IDs")
    if set(statuses) != {job["job_id"] for job in jobs}:
        raise ValueError("Job status coverage differs from plan")
    problems = []
    control = []
    prediction = []
    selected = {}
    for job in jobs:
        identity = job["job_id"]
        source = inventory[job["checkpoint_id"]]
        selected[job["checkpoint_id"]] = dict(
            checkpoint_id=job["checkpoint_id"], checkpoint_sha256=source["checkpoint_sha256"],
            method=source.get("method"), run_id=source.get("run_id"),
            shift_parameter=source.get("shift_parameter"), shift_value=source.get("shift_value"),
            adaptation_seed=source.get("adaptation_seed"),
            environment_steps=source.get("environment_steps"))
        status = statuses[identity]["status"]
        checkpoint_path = Path(job["checkpoint_path"])
        if not checkpoint_path.is_file() or _sha(checkpoint_path) != source["checkpoint_sha256"]:
            problems.append(dict(job_id=identity, status="CHECKPOINT_SOURCE_HASH_MISMATCH"))
        if status != "PASS":
            problems.append(dict(job_id=identity, status=status,
                                 detail=statuses[identity].get("error") or
                                        statuses[identity].get("reason")))
            continue
        path = root / "raw" / job["metric"] / (identity + ".json")
        if not path.is_file():
            problems.append(dict(job_id=identity, status="MISSING_RAW_RECORD"))
            continue
        raw = json.loads(path.read_text())
        if raw.get("job_id") != identity or raw.get("checkpoint_id") != job["checkpoint_id"]:
            problems.append(dict(job_id=identity, status="RAW_IDENTITY_MISMATCH"))
            continue
        if job["metric"] == "control":
            if raw.get("evaluation_environment") != job["environment"] or raw.get("evaluation_seed") != job["evaluation_seed"]:
                problems.append(dict(job_id=identity, status="CONTROL_CONDITION_MISMATCH"))
                continue
            if not 0 < raw.get("episode_length", 0) <= protocol["evaluation"]["episode_horizon"]:
                problems.append(dict(job_id=identity, status="INVALID_EPISODE_LENGTH"))
                continue
            for key in ("episode_return", "discounted_return"):
                if not math.isfinite(float(raw[key])):
                    problems.append(dict(job_id=identity, status="NONFINITE_CONTROL_METRIC"))
            control.append(dict(job_id=identity, checkpoint_id=job["checkpoint_id"],
                                environment=json.dumps(job["environment"], sort_keys=True),
                                evaluation_seed=job["evaluation_seed"],
                                episode_horizon=protocol["evaluation"]["episode_horizon"],
                                episode_length=raw["episode_length"],
                                episode_return=raw["episode_return"],
                                discounted_return=raw["discounted_return"],
                                physical_parameter_actual=raw.get("physical_parameter_actual"),
                                physical_parameter_nominal=raw.get("physical_parameter_nominal")))
        elif job["metric"] == "prediction":
            bank_path = Path(job["bank_dir"]) / job["bank_file"]
            if not bank_path.is_file() or _sha(bank_path) != job["bank_sha256"]:
                problems.append(dict(job_id=identity, status="BANK_SOURCE_HASH_MISMATCH"))
            if raw.get("bank_sha256") != job["bank_sha256"] or raw.get("bank_seed") != job["evaluation_seed"]:
                problems.append(dict(job_id=identity, status="BANK_IDENTITY_MISMATCH"))
                continue
            for item in raw.get("metrics", []):
                if not math.isfinite(float(item["latent_mse"])):
                    problems.append(dict(job_id=identity, status="NONFINITE_PREDICTION_METRIC"))
                prediction.append(dict(job_id=identity, checkpoint_id=job["checkpoint_id"],
                                       bank_seed=job["evaluation_seed"],
                                       bank_condition=json.dumps(job["environment"], sort_keys=True),
                                       bank_sha256=job["bank_sha256"],
                                       horizon=item["horizon"], start=item["start"],
                                       latent_mse=item["latent_mse"]))
        else:
            problems.append(dict(job_id=identity, status="UNSUPPORTED_METRIC"))
    paired = _csv(root / "tables" / "paired_comparisons.csv")
    if len({row["method"] for row in selected.values()}) < 2 and paired:
        problems.append(dict(status="INVALID_PAIRED_COMPARISON", rows=len(paired)))
    control_table = _csv(root / "tables" / "control_episodes.csv")
    prediction_table = _csv(root / "tables" / "prediction_metrics.csv")
    if len(control_table) != len(control) or len(prediction_table) != len(prediction):
        problems.append(dict(status="TABLE_RAW_COUNT_MISMATCH",
                             control_table=len(control_table), control_raw=len(control),
                             prediction_table=len(prediction_table), prediction_raw=len(prediction)))
    return dict(status="PASS" if not problems else "FAIL", checkpoint_count=len(selected),
                job_count=len(jobs), status_counts=dict(Counter(x["status"] for x in statuses.values())),
                checkpoints=list(selected.values()), control=control, prediction=prediction,
                prediction_bank_files=len({(row["bank_seed"], row["bank_sha256"]) for row in prediction}),
                adaptation_seed_count=len({row["adaptation_seed"] for row in selected.values()}),
                paired_comparison_rows=len(paired),
                model_invariance="RUNNER_ASSERTED_FOR_PASS_JOBS_NOT_INDEPENDENTLY_RECORDED",
                problems=problems)


def write_review(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "evaluation_review.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in ("control", "prediction"):
        rows = report[name]
        with (output_dir / (name + "_verified.csv")).open("w", newline="") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (output_dir / "summary.md").write_text(
        "# Saved evaluation review\n\n"
        f"Status: {report['status']}\n\n"
        f"Checkpoints: {report['checkpoint_count']}; jobs: {report['job_count']}; "
        f"adaptation seeds: {report['adaptation_seed_count']}.\n\n"
        f"Control episodes: {len(report['control'])}; prediction samples: {len(report['prediction'])}.\n\n"
        f"Paired method comparison rows: {report['paired_comparison_rows']}.\n\n"
        "Model invariance was asserted by the evaluation runner for PASS jobs; "
        "the artifact does not contain before/after model hashes.\n")

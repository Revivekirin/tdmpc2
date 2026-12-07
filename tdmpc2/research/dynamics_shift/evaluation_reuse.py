"""Reuse exact completed jobs from a prior evaluation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _key(job: dict[str, Any]) -> str:
    identity = {name: job.get(name) for name in (
        "checkpoint_id", "metric", "environment", "evaluation_seed")}
    if job.get("metric") == "prediction":
        identity.update(bank_sha256=job.get("bank_sha256"),
                        bank_reference_checkpoint_sha256=job.get("bank_reference_checkpoint_sha256"))
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def reusable_results(directory: Path, new_jobs: list[dict[str, Any]],
                     protocol: dict[str, Any], nominal_sha: str) -> dict[str, dict[str, Any]]:
    """Return only raw PASS jobs with matched source, model, settings and bank."""
    root = directory.resolve(strict=True)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("nominal_checkpoint_sha256") != nominal_sha:
        raise ValueError("Reuse source has a different nominal checkpoint")
    prior_protocol = json.loads((root / "evaluation_protocol.json").read_text())
    prior_plan = json.loads((root / "evaluation_plan.json").read_text())
    prior_status = json.loads((root / "execution_status.json").read_text())
    evaluation_fields = ("episode_horizon", "discount", "deterministic")
    control_compatible = all(prior_protocol["evaluation"].get(key) ==
                             protocol["evaluation"].get(key) for key in evaluation_fields)
    prediction_compatible = (prior_protocol.get("prediction", {}).get("horizons", [1, 3]) ==
                             protocol.get("prediction", {}).get("horizons", [1, 3]) and
                             prior_protocol.get("prediction", {}).get("start_stride", 100) ==
                             protocol.get("prediction", {}).get("start_stride", 100))
    old = {}
    for job in prior_plan["jobs"]:
        if prior_status.get(job["job_id"], {}).get("status") == "PASS":
            old[_key(job)] = job
    result = {}
    for job in new_jobs:
        metric = job["metric"]
        if metric not in ("control", "prediction") or (
                metric == "control" and not control_compatible) or (
                metric == "prediction" and not prediction_compatible):
            continue
        source = old.get(_key(job))
        if not source:
            continue
        path = root / "raw" / metric / (source["job_id"] + ".json")
        try:
            raw_bytes = path.read_bytes()
            raw = json.loads(raw_bytes)
        except (OSError, json.JSONDecodeError):
            continue
        if (raw.get("job_id") != source["job_id"] or
                raw.get("checkpoint_id") != job["checkpoint_id"]):
            continue
        if metric == "control" and (raw.get("evaluation_environment") != job["environment"] or
                                    raw.get("evaluation_seed") != job["evaluation_seed"]):
            continue
        if metric == "prediction" and (raw.get("bank_sha256") != job["bank_sha256"] or
                                       raw.get("bank_seed") != job["evaluation_seed"]):
            continue
        result[job["job_id"]] = dict(raw, job_id=job["job_id"],
                                     reused_from_job_id=source["job_id"],
                                     reused_from_raw_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                                     reused_from_dir=str(root))
    return result

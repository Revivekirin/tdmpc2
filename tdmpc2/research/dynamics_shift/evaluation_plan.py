"""Deterministic checkpoint selection and evaluation job planning."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_inventory(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError("Expected checkpoint inventory list")
    return value


def load_protocol(path: Path) -> dict[str, Any]:
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("YAML protocol requires PyYAML") from exc
        value = yaml.safe_load(path.read_text())
    else:
        value = json.loads(path.read_text())
    if not isinstance(value, dict) or not isinstance(value.get("evaluation"), dict):
        raise ValueError("Protocol requires an evaluation mapping")
    seeds = value["evaluation"].get("evaluation_seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds):
        raise ValueError("Provide explicit integer evaluation seeds")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Evaluation seeds must be unique")
    if type(value["evaluation"].get("episode_horizon")) is not int or value["evaluation"]["episode_horizon"] <= 0:
        raise ValueError("Provide positive episode_horizon")
    discount = value["evaluation"].get("discount")
    if type(discount) not in (int, float) or not math.isfinite(discount) or not 0 < discount <= 1:
        raise ValueError("Provide discount in (0, 1]")
    if type(value["evaluation"].get("deterministic")) is not bool:
        raise ValueError("Specify deterministic as a boolean")
    return value


def make_plan(inventory: list[dict[str, Any]], protocol: dict[str, Any],
              metrics: list[str], bank_dir: Path | None = None) -> dict[str, Any]:
    if not metrics or any(not isinstance(metric, str) or not metric for metric in metrics):
        raise ValueError("Specify at least one metric")
    selection = protocol.get("selection", {})
    if not isinstance(selection, dict):
        raise ValueError("Selection must be a mapping")
    def selected(row: dict[str, Any]) -> bool:
        ids = selection.get("checkpoint_ids")
        if ids is not None and row.get("checkpoint_id") not in ids:
            return False
        prefixes = selection.get("run_prefixes")
        if prefixes is not None and not any(
                str(row.get("run_id", "")) == prefix.rstrip("/") or
                str(row.get("run_id", "")).startswith(prefix.rstrip("/") + "/")
                for prefix in prefixes):
            return False
        for key, field in (("methods", "method"), ("adaptation_seeds", "adaptation_seed"),
                           ("snapshot_budgets", "environment_steps"), ("environments", "environment")):
            values = selection.get(key)
            if values is not None and row.get(field) not in values:
                return False
        return True
    eligible = [row for row in inventory if selected(row) and
                row.get("evaluation_eligibility") == "ELIGIBLE"]
    excluded = [dict(checkpoint_id=row.get("checkpoint_id"),
                     reason="SELECTION" if not selected(row) else
                     row.get("evaluation_eligibility", "UNVERIFIED"))
                for row in inventory if not selected(row) or
                row.get("evaluation_eligibility") != "ELIGIBLE"]
    environments = protocol["evaluation"].get("conditions")
    if any(metric != "prediction" for metric in metrics) and (
            not isinstance(environments, list) or not environments):
        raise ValueError("Protocol requires explicit evaluation conditions")
    environments = environments or []
    seeds = protocol["evaluation"]["evaluation_seeds"]
    jobs = []
    protocol_hash = digest(protocol)
    banks = []
    bank_reference = None
    if set(metrics) & {"prediction", "geometry"}:
        if bank_dir is None:
            raise ValueError("Prediction or geometry planning requires a fixed bank directory")
        from .evaluation_bank import bank_index, bank_provenance
        banks = bank_index(bank_dir)
        bank_seeds = selection.get("bank_seeds")
        bank_parameters = selection.get("bank_parameters")
        bank_severities = selection.get("bank_severities")
        banks = [bank for bank in banks
                 if (bank_seeds is None or bank["seed"] in bank_seeds) and
                 (bank_parameters is None or bank["condition"].get("parameter") in bank_parameters) and
                 (bank_severities is None or bank["condition"].get("severity") in bank_severities)]
        if not banks:
            raise ValueError("No bank trajectories match selected bank seeds or conditions")
        bank_reference = bank_provenance(bank_dir)["expected_checkpoint_sha256"]
    for row in eligible:
        for metric in metrics:
            if metric in ("prediction", "geometry"):
                for bank in banks:
                    identity = dict(checkpoint_id=row["checkpoint_id"],
                                    checkpoint_path=row["resolved_path"],
                                    protocol_sha256=protocol_hash,
                                    environment=bank["condition"],
                                    evaluation_seed=bank["seed"], metric=metric,
                                    bank_file=bank["file"], bank_sha256=bank["sha256"],
                                    bank_dir=str(bank_dir.resolve()),
                                    bank_reference_checkpoint_sha256=bank_reference)
                    jobs.append(dict(job_id=digest(identity), **identity, status="NOT_RUN"))
                continue
            for condition in environments:
                if not isinstance(condition, dict):
                    raise ValueError("Every evaluation condition must be a mapping")
                for seed in seeds:
                    identity = dict(checkpoint_id=row["checkpoint_id"],
                                    checkpoint_path=row["resolved_path"],
                                    protocol_sha256=protocol_hash, environment=condition,
                                    evaluation_seed=seed, metric=metric)
                    jobs.append(dict(job_id=digest(identity), **identity, status="NOT_RUN"))
    return dict(schema_version=1, protocol_sha256=protocol_hash, checkpoint_count=len(eligible),
                excluded=excluded, jobs=jobs, job_count=len(jobs),
                prediction_bank_files=len(banks),
                estimated_episodes=sum(job["metric"] == "control" for job in jobs),
                estimated_control_transitions=sum(job["metric"] == "control" for job in jobs) *
                                              protocol["evaluation"]["episode_horizon"])

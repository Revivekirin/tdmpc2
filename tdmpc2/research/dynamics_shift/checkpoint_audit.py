"""Read-only, CPU-only inventory of historical NS-Gym checkpoints."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

SNAPSHOT = re.compile(r"snapshot-(\d+)\.pt$")
FILES = {"model.pt", "optimizers.pt", "manifest.json", "completion.json", "metadata.json"}
FIELDS = (
    "checkpoint_id", "run_id", "logical_path", "resolved_path", "checkpoint_format",
    "checkpoint_sha256", "parent_checkpoint_sha256", "method", "optimizer",
    "dynamics_objective", "dynamics_horizon", "q_objective", "gradient_coupling",
    "sam_radius_train", "learning_rate", "replay_source",
    "environment", "shift_parameter", "shift_value", "adaptation_seed",
    "environment_steps", "dynamics_optimizer_steps", "q_optimizer_steps",
    "backward_count", "batch_size", "update_interval", "recorded_source_revision",
    "audit_source_revision", "static_status", "load_status",
    "run_completion_status", "evaluation_eligibility", "size_bytes", "issues",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def discover(root: Path) -> tuple[list[Path], list[dict[str, str]]]:
    """Walk logical paths, following internal aliases without following cycles."""
    root = root.resolve(strict=True)
    found: list[Path] = []
    issues: list[dict[str, str]] = []
    pending: list[tuple[Path, frozenset[Path]]] = [(root, frozenset())]
    while pending:
        directory, ancestors = pending.pop()
        try:
            physical = directory.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            issues.append(dict(path=str(directory), code="BROKEN_OR_CYCLIC_SYMLINK", detail=str(exc)))
            continue
        if physical in ancestors:
            issues.append(dict(path=str(directory), code="SYMLINK_CYCLE", detail=str(physical)))
            continue
        ancestors = ancestors | {physical}
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as exc:
            issues.append(dict(path=str(directory), code="UNREADABLE_DIRECTORY", detail=str(exc)))
            continue
        for entry in entries:
            path = Path(entry.path)
            if entry.is_symlink():
                try:
                    target = path.resolve(strict=True)
                except (OSError, RuntimeError) as exc:
                    issues.append(dict(path=str(path), code="BROKEN_OR_CYCLIC_SYMLINK", detail=str(exc)))
                    continue
                if not _within(target, root):
                    issues.append(dict(path=str(path), code="EXTERNAL_SYMLINK", detail=str(target)))
                    continue
                if target.is_dir():
                    issues.append(dict(path=str(path), code="DIRECTORY_ALIAS", detail=str(target)))
                    pending.append((path, ancestors))
                    continue
                if path.name in FILES or SNAPSHOT.fullmatch(path.name) or (
                    target.name == "model.pt" or SNAPSHOT.fullmatch(target.name)):
                    found.append(path)
                continue
            if entry.is_dir(follow_symlinks=False):
                pending.append((path, ancestors))
            elif entry.is_file(follow_symlinks=False) and (
                path.name in FILES or SNAPSHOT.fullmatch(path.name)
            ):
                found.append(path)
    return sorted(set(found)), issues


def _nearest(directory: Path, root: Path, name: str) -> dict[str, Any] | None:
    while _within(directory, root):
        value = _json(directory / name)
        if value is not None:
            return value
        if directory == root:
            break
        directory = directory.parent
    return None


def _value(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)


def _identity(manifest: dict[str, Any]) -> dict[str, Any]:
    value = manifest.get("identity")
    return value if isinstance(value, dict) else {}


def _config(manifest: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    value = _value(manifest.get("configuration"), metadata.get("config"), manifest.get("protocol"))
    return value if isinstance(value, dict) else {}


def _method(identity: dict[str, Any], config: dict[str, Any]) -> str | None:
    raw = _value(identity.get("method"), config.get("method"))
    if raw is None:
        return "nominal" if config.get("nsgym", {}).get("mode") == "nominal" else None
    return "dynamics_only_" + str(raw) if raw in ("decision", "episode") else str(raw)


def _snapshot_steps(path: Path) -> tuple[int | None, int | None]:
    """Read exact counters saved in an adaptation snapshot; never infer from budget."""
    try:
        import torch
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            return None, None
        dynamics = payload.get("predictor_optimizer_steps")
        q = payload.get("critic_optimizer_steps")
        return (dynamics if type(dynamics) is int else None,
                q if type(q) is int else None)
    except Exception:
        return None, None


@lru_cache(maxsize=4)
def _reference_state(path: str, size: int, mtime_ns: int):
    import torch
    from .checkpoint_load import resolved_model_state
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return resolved_model_state(payload)


def _load(path: Path, *, allow_legacy_pickle: bool, reference_model: Path | None,
          method: str | None, expect_identical: bool = False) -> tuple[str, list[str]]:
    try:
        import torch
    except ImportError:
        return "UNVERIFIED", ["TORCH_UNAVAILABLE"]
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not allow_legacy_pickle:
            return "UNVERIFIED", ["WEIGHTS_ONLY_LOAD_FAILED:" + type(exc).__name__]
        try:
            value = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as legacy_exc:
            return "FAIL", ["DESERIALIZATION_FAILED:" + type(legacy_exc).__name__]
    if not isinstance(value, dict):
        return "FAIL", ["NOT_A_MAPPING"]
    from .checkpoint_load import resolved_model_state
    reference_state = None
    if reference_model is not None and path.resolve() != reference_model.resolve():
        try:
            stats = reference_model.stat()
            reference_state = _reference_state(str(reference_model.resolve()),
                                               stats.st_size, stats.st_mtime_ns)
        except Exception as exc:
            return "UNVERIFIED", ["REFERENCE_MODEL_UNREADABLE:" + type(exc).__name__]
    try:
        model = resolved_model_state(value, reference_state)
    except ValueError as exc:
        if "requires a nominal model" in str(exc):
            return "UNVERIFIED", ["ADAPTER_ONLY_REQUIRES_NOMINAL_REFERENCE"]
        return "FAIL", ["INVALID_MODEL_PAYLOAD:" + str(exc)]
    required = ("_encoder.", "_dynamics.", "_reward.", "_Qs.", "_pi.")
    missing = [prefix for prefix in required
               if not any(isinstance(key, str) and key.startswith(prefix) for key in model)]
    if missing:
        return "FAIL", ["MISSING_MODEL_MODULE:" + ",".join(missing)]
    if any(not isinstance(key, str) or not isinstance(tensor, torch.Tensor)
           for key, tensor in model.items()):
        return "FAIL", ["INVALID_MODEL_STATE_ENTRY"]
    tensors: list[Any] = []
    def visit(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            tensors.append(item)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)
    visit(value)
    if not tensors:
        return "UNVERIFIED", ["NO_TENSORS_FOUND"]
    if any(t.is_floating_point() and not bool(torch.isfinite(t).all()) for t in tensors):
        return "FAIL", ["NONFINITE_TENSOR"]
    if reference_state is not None:
        from .checkpoint_load import compare_model_states, mutable_prefixes
        try:
            frozen_prefixes = () if expect_identical else mutable_prefixes(method)
            comparison = compare_model_states(reference_state, model,
                                              frozen_prefixes or ())
        except Exception as exc:
            return "UNVERIFIED", ["REFERENCE_MODEL_UNREADABLE:" + type(exc).__name__]
        if not comparison["compatible"]:
            return "FAIL", ["MODEL_SCHEMA_INCOMPATIBLE"]
        if frozen_prefixes is not None and not comparison["frozen_unchanged"]:
            return "FAIL", ["ZERO_STEP_NOT_NOMINAL" if expect_identical else
                            "FROZEN_MODEL_MODULE_CHANGED"]
    return "PASS", []


def audit(root: Path, *, validate_load: bool = False,
          allow_legacy_pickle: bool = False, audit_revision: str | None = None,
          reference_model: Path | None = None
          ) -> dict[str, Any]:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    files, issues = discover(root)
    for manifest_path in (p for p in files if p.name == "manifest.json"):
        manifest = _json(manifest_path) or {}
        if not isinstance(manifest.get("identity"), dict):
            continue
        if "snapshot" in manifest and "snapshot_sha256" in manifest:
            # Evaluation manifest points to a previously saved training snapshot.
            continue
        config = manifest.get("configuration") or {}
        budgets = config.get("snapshot_budgets")
        if budgets is None and isinstance(manifest.get("requested_transitions"), int):
            budgets = [manifest["requested_transitions"]]
        if not isinstance(budgets, list):
            continue
        actual = {int(match.group(1)) for p in files
                  if p.parent == manifest_path.parent
                  for match in [SNAPSHOT.fullmatch(p.name)] if match}
        for budget in budgets:
            if isinstance(budget, int) and budget not in actual:
                issues.append(dict(path=str(manifest_path.parent), code="MISSING_SNAPSHOT",
                                   detail=str(budget)))
    checkpoints = [p for p in files if p.name == "model.pt" or SNAPSHOT.fullmatch(p.name)]
    by_resolved: dict[Path, list[Path]] = defaultdict(list)
    for path in checkpoints:
        by_resolved[path.resolve()].append(path)
    records: list[dict[str, Any]] = []
    for resolved, paths in sorted(by_resolved.items(), key=lambda item: str(item[0])):
        path = next((p for p in paths if not p.is_symlink()), paths[0])
        manifest = _nearest(path.parent, root, "manifest.json") or {}
        completion = _nearest(path.parent, root, "completion.json") or {}
        metadata = _nearest(path.parent, root, "metadata.json") or {}
        identity = _identity(manifest)
        config = _config(manifest, metadata)
        filename_budget = SNAPSHOT.fullmatch(path.name) or SNAPSHOT.fullmatch(resolved.name)
        budget = int(filename_budget.group(1)) if filename_budget else metadata.get("environment_transitions")
        problems: list[str] = []
        if not metadata and path.name == "model.pt":
            problems.append("MISSING_METADATA")
        if path.name == "model.pt" and not (path.parent / "optimizers.pt").is_file():
            problems.append("MISSING_OPTIMIZERS")
        if filename_budget and not manifest:
            problems.append("MISSING_MANIFEST")
        if not completion:
            problems.append("MISSING_COMPLETION")
        metrics = completion.get("metrics") or {}
        final_snapshot = bool(filename_budget and (
            completion.get("transitions") == budget or
            metrics.get("adaptation_transitions") == budget or
            Path(str(completion.get("snapshot", ""))).name == path.name))
        expected = _value(metadata.get("model_sha256") if path.name == "model.pt" else None,
                          completion.get("snapshot_sha256") if final_snapshot else None)
        if expected is None:
            problems.append("NO_RECORDED_CHECKPOINT_HASH")
        size = path.stat().st_size
        if size == 0:
            problems.append("EMPTY_CHECKPOINT")
        digest = sha256(path)
        if expected is not None and expected != digest:
            problems.append("HASH_MISMATCH")
        if len(paths) > 1:
            issues.append(dict(path=str(path), code="DUPLICATE_ALIAS", detail="; ".join(map(str, paths))))
        status = "FAIL" if any(x in problems for x in ("EMPTY_CHECKPOINT", "HASH_MISMATCH")) else (
            "UNVERIFIED" if problems else "PASS")
        load_status, load_issues = ("NOT_RUN", [])
        if validate_load and status != "FAIL":
            load_status, load_issues = _load(
                path, allow_legacy_pickle=allow_legacy_pickle,
                reference_model=reference_model, method=_method(identity, config),
                expect_identical=budget == 0 and path.name != "model.pt")
        problems.extend(load_issues)
        method = _method(identity, config)
        snapshot_dynamics, snapshot_q = _snapshot_steps(path) if filename_budget else (None, None)
        shift = identity.get("parameter")
        source = _value(manifest.get("source_revision"), metadata.get("provenance", {}).get("git_sha"))
        record = dict.fromkeys(FIELDS)
        blocking = {"MISSING_METADATA", "MISSING_OPTIMIZERS", "MISSING_MANIFEST",
                    "EMPTY_CHECKPOINT", "HASH_MISMATCH"}
        eligible = bool(method and not blocking.intersection(problems) and
                        (status == "PASS" and load_status in ("NOT_RUN", "PASS") or
                         load_status == "PASS"))
        eligibility = ("ELIGIBLE" if eligible else
                       "LOAD_REQUIRED" if method and not blocking.intersection(problems) and
                       load_status in ("NOT_RUN", "UNVERIFIED") else "UNVERIFIED")
        checkpoint_id = hashlib.sha256(
            (str(resolved.relative_to(root)) + ":" + digest).encode()).hexdigest()
        record.update(
            checkpoint_id=checkpoint_id, run_id=str(path.parent.relative_to(root)),
            logical_path=str(path), resolved_path=str(resolved),
            checkpoint_format="nominal_model" if path.name == "model.pt" else "adaptation_snapshot",
            checkpoint_sha256=digest, parent_checkpoint_sha256=manifest.get("checkpoint_sha256"),
            method=method, optimizer=config.get("predictor_update_strategy"),
            dynamics_objective=config.get("dynamics_objective"),
            dynamics_horizon=_value(config.get("rollout_horizon"), config.get("dynamics_horizon")),
            q_objective=config.get("critic_objective"), gradient_coupling=config.get("q_gradient_input"),
            sam_radius_train=config.get("sam_radius"), learning_rate=config.get("lr"),
            replay_source=config.get("replay_source"),
            environment=_value(config.get("task"),
                               (manifest.get("checkpoint_config") or {}).get("task"),
                               ((manifest.get("checkpoint_metadata") or {}).get("config") or {}).get("task"),
                               metadata.get("config", {}).get("task")),
            shift_parameter=shift, shift_value=identity.get("severity"),
            adaptation_seed=identity.get("adaptation_seed"), environment_steps=budget,
            dynamics_optimizer_steps=_value(
                snapshot_dynamics,
                completion.get("dynamics_steps") if final_snapshot else None,
                metrics.get("gradient_update_steps") if final_snapshot else None,
                metadata.get("optimizer_updates") if path.name == "model.pt" else None),
            q_optimizer_steps=_value(snapshot_q,
                                     completion.get("q_steps") if final_snapshot else None),
            backward_count=_value(completion.get("backward_count"),
                                  completion.get("optimizer_step_calls")) if final_snapshot else None,
            batch_size=config.get("batch_size"), update_interval=config.get("update_every_decisions"),
            recorded_source_revision=source, audit_source_revision=audit_revision,
            static_status=status, load_status=load_status,
            run_completion_status=completion.get("status", "UNVERIFIED"),
            evaluation_eligibility=eligibility,
            size_bytes=size, issues=problems,
        )
        record["logical_aliases"] = [str(p) for p in paths]
        records.append(record)
    return dict(schema_version=1, results_root=str(root), checkpoints=records, issues=issues,
                summary=dict(discovered=len(checkpoints), unique_checkpoints=len(records),
                             by_status=dict(Counter(r["static_status"] for r in records)),
                             by_load_status=dict(Counter(r["load_status"] for r in records))))


def write_inventory(report: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(
        dict(schema_version=1, results_root=report["results_root"]), indent=2) + "\n")
    (output / "checkpoint_inventory.json").write_text(json.dumps(report["checkpoints"], indent=2) + "\n")
    with (output / "checkpoint_inventory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in report["checkpoints"]:
            writer.writerow({**record, "issues": ";".join(record["issues"])})
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in report["checkpoints"]:
        runs[record["run_id"]].append(record)
    tables = {
        "run_inventory.csv": (("run_id", "checkpoints", "status"), [
            dict(run_id=run, checkpoints=len(rows),
                 status="FAIL" if any(r["static_status"] == "FAIL" or
                                      r["run_completion_status"] == "FAIL" for r in rows) else
                        "UNVERIFIED" if any(r["static_status"] != "PASS" or
                                            r["run_completion_status"] != "PASS" for r in rows) else "PASS")
            for run, rows in sorted(runs.items())]),
        "method_coverage.csv": (
            ("method", "optimizer", "dynamics_objective", "dynamics_horizon",
             "q_objective", "sam_radius_train", "checkpoints"), [
                dict(zip(("method", "optimizer", "dynamics_objective", "dynamics_horizon",
                          "q_objective", "sam_radius_train"), identity),
                     checkpoints=count)
                for identity, count in sorted(Counter(
                    tuple(str(r[key]) for key in (
                        "method", "optimizer", "dynamics_objective", "dynamics_horizon",
                        "q_objective", "sam_radius_train"))
                    for r in report["checkpoints"]).items())]),
        "snapshot_coverage.csv": (("method", "environment_steps", "checkpoints"), [
            dict(method=method, environment_steps=budget, checkpoints=count)
            for (method, budget), count in sorted(Counter(
                (str(r["method"]), str(r["environment_steps"])) for r in report["checkpoints"]).items())]),
    }
    for name, (fields, rows) in tables.items():
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    with (output / "comparability_matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "checkpoint_id", "parent_checkpoint_sha256", "method", "optimizer",
            "dynamics_objective", "dynamics_horizon", "q_objective", "sam_radius_train",
            "environment", "shift_parameter", "shift_value", "adaptation_seed",
            "environment_steps"))
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in report["checkpoints"])
    (output / "issues.json").write_text(json.dumps(report["issues"] + [
        dict(path=row["logical_path"], code=issue)
        for row in report["checkpoints"] for issue in row["issues"]], indent=2) + "\n")
    (output / "summary.md").write_text(
        "# Checkpoint audit\n\n" +
        f"Unique checkpoints: {report['summary']['unique_checkpoints']}\n\n" +
        "\n".join(f"- {key}: {value}" for key, value in report["summary"]["by_status"].items()) + "\n")

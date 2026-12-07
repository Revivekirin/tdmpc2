"""Conservative review of an existing checkpoint inventory and its provenance."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

REQUIRED_AUDIT_FILES = (
    "manifest.json", "checkpoint_inventory.json", "checkpoint_inventory.csv",
    "issues.json", "run_inventory.csv", "method_coverage.csv",
    "snapshot_coverage.csv", "comparability_matrix.csv", "summary.md",
)
OPTIONAL_FIELDS = (
    "optimizer", "dynamics_objective", "dynamics_horizon", "q_objective",
    "sam_radius_train", "learning_rate", "replay_source", "environment",
    "shift_parameter", "shift_value", "adaptation_seed", "environment_steps",
    "dynamics_optimizer_steps", "q_optimizer_steps", "backward_count",
    "batch_size", "update_interval", "recorded_source_revision",
)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _counts(rows: list[dict[str, Any]], field: str, label: str) -> list[dict[str, Any]]:
    counts = Counter(str(row.get(field)) for row in rows)
    return [{label: name, "checkpoints": count} for name, count in sorted(counts.items())]


def review(audit_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Copy audit artifacts byte-for-byte and write a separate interpreted review."""
    audit_dir = audit_dir.resolve(strict=True)
    if not audit_dir.is_dir() or output_dir.exists():
        raise ValueError("Audit source must be a directory and output must not exist")
    absent = [name for name in REQUIRED_AUDIT_FILES if not (audit_dir / name).is_file()]
    if absent:
        raise ValueError("Incomplete audit source: " + ", ".join(absent))
    source_manifest = json.loads((audit_dir / "manifest.json").read_text())
    inventory = json.loads((audit_dir / "checkpoint_inventory.json").read_text())
    issues = json.loads((audit_dir / "issues.json").read_text())
    if not isinstance(source_manifest, dict) or not isinstance(inventory, list) or not isinstance(issues, list):
        raise ValueError("Malformed audit artifacts")
    if not source_manifest.get("results_root") or not source_manifest.get("schema_version"):
        raise ValueError("Audit provenance is incomplete")
    source_hashes = {name: file_hash(audit_dir / name) for name in REQUIRED_AUDIT_FILES}
    output_dir.mkdir(parents=True, exist_ok=False)
    copied = output_dir / "inventory"
    copied.mkdir()
    for name in REQUIRED_AUDIT_FILES:
        shutil.copy2(audit_dir / name, copied / name)
        if file_hash(copied / name) != source_hashes[name]:
            raise IOError("Audit copy hash mismatch: " + name)
    (output_dir / "relocation_manifest.json").write_text(json.dumps(dict(
        source_audit_dir=str(audit_dir), copied_audit_dir=str(copied.resolve()),
        results_root=source_manifest["results_root"],
        audit_schema_version=source_manifest["schema_version"],
        source_and_copy_sha256=source_hashes), indent=2) + "\n")

    review_dir = output_dir / "audit_review"
    review_dir.mkdir()
    unverified = [row for row in inventory if row.get("static_status") == "UNVERIFIED"]
    reasons = Counter(issue for row in unverified for issue in row.get("issues", []))
    _write_csv(review_dir / "issue_summary.csv", [
        dict(reason=reason, checkpoints=count) for reason, count in sorted(reasons.items())],
        ("reason", "checkpoints"))
    for name, field, label in (
        ("issue_by_method.csv", "method", "method"),
        ("issue_by_format.csv", "checkpoint_format", "checkpoint_format"),
        ("issue_by_budget.csv", "environment_steps", "environment_steps"),
    ):
        _write_csv(review_dir / name, _counts(unverified, field, label), (label, "checkpoints"))
    shift_counts = Counter((str(row.get("shift_parameter")), str(row.get("shift_value")))
                           for row in unverified)
    _write_csv(review_dir / "issue_by_shift.csv", [
        dict(shift_parameter=parameter, shift_value=value, checkpoints=count)
        for (parameter, value), count in sorted(shift_counts.items())],
        ("shift_parameter", "shift_value", "checkpoints"))
    missing = Counter(field for row in unverified for field in OPTIONAL_FIELDS
                      if row.get(field) is None)
    _write_csv(review_dir / "unrecorded_fields.csv", [
        dict(field=field, checkpoints=count) for field, count in sorted(missing.items())],
        ("field", "checkpoints"))

    updated = []
    eligibility = []
    for row in inventory:
        row = dict(row)
        static = row.get("static_status", "UNVERIFIED")
        loaded = row.get("load_status", "NOT_RUN")
        parent = row.get("parent_checkpoint_sha256")
        row.update(
            provenance_status="RECORDED_PARTIAL" if parent and row.get("recorded_source_revision")
                              else "UNVERIFIED",
            control_status="FAIL" if static == "FAIL" or loaded == "FAIL" else
                           "PENDING_LOAD" if loaded != "PASS" else
                           "PENDING_REFERENCE" if not parent and row.get("method") != "nominal"
                           else "ELIGIBLE_PENDING_RUNTIME",
            prediction_status="FAIL" if static == "FAIL" or loaded == "FAIL" else
                              "PENDING_LOAD" if loaded != "PASS" else "PENDING_BANK_AND_RUNTIME",
            geometry_status="FAIL" if static == "FAIL" or loaded == "FAIL" else
                            "PENDING_LOAD" if loaded != "PASS" else "PENDING_BANK_AND_RUNTIME",
            matched_comparison_status="PENDING_PROTOCOL_AND_COUNTERPARTS",
            resume_status="PENDING_JOB_PLAN",
        )
        updated.append(row)
        eligibility.append({key: row.get(key) for key in (
            "checkpoint_id", "run_id", "method", "static_status", "load_status",
            "run_completion_status", "provenance_status", "control_status",
            "prediction_status", "geometry_status", "matched_comparison_status",
            "resume_status")})
    (review_dir / "updated_inventory.json").write_text(json.dumps(updated, indent=2) + "\n")
    _write_csv(review_dir / "updated_inventory.csv", [
        {key: json.dumps(value) if isinstance(value, (dict, list)) else value
         for key, value in row.items()} for row in updated], tuple(updated[0]) if updated else ())
    _write_csv(review_dir / "eligibility_matrix.csv", eligibility,
               tuple(eligibility[0]) if eligibility else ())
    alias_paths = sum(max(0, len(row.get("logical_aliases", [])) - 1) for row in inventory)
    summary = dict(unique_checkpoints=len(inventory), static_unverified=len(unverified),
                   static_pass=sum(row.get("static_status") == "PASS" for row in inventory),
                   static_fail=sum(row.get("static_status") == "FAIL" for row in inventory),
                   load_pass=sum(row.get("load_status") == "PASS" for row in inventory),
                   load_not_run=sum(row.get("load_status") == "NOT_RUN" for row in inventory),
                   parent_recorded=sum(bool(row.get("parent_checkpoint_sha256")) for row in inventory),
                   alias_paths=alias_paths, issues_in_source=len(issues),
                   unverified_reasons=dict(sorted(reasons.items())))
    (review_dir / "summary.md").write_text(
        "# Audit review\n\n" + "\n".join(f"- {key}: {value}" for key, value in summary.items()) + "\n")
    (review_dir / "legacy_schema_report.md").write_text(
        "# Historical metadata interpretation\n\n"
        "Fields absent from an inventory row are unrecorded, not evidence of a failed run. "
        "Snapshot-specific optimizer steps are unknown when only final-run metadata exists. "
        "This review does not deserialize models or infer missing historical facts. "
        "`RECORDED_PARTIAL` records source identifiers but does not verify their authenticity.\n\n"
        f"Source audit schema: {source_manifest['schema_version']}; "
        f"results root: `{source_manifest['results_root']}`.\n")
    return summary

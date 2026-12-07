"""Select existing checkpoints for evaluation without inventing missing snapshots."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
from html import escape
import json
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _matches(run_id: str, prefix: str) -> bool:
    base = prefix.rstrip("/")
    return run_id == base or run_id.startswith(base + "/")


def _status(row: dict[str, Any], evaluated: set[str]) -> str:
    if row.get("static_status") == "FAIL" or row.get("load_status") == "FAIL":
        return "FAIL"
    if row["checkpoint_id"] in evaluated:
        return "REAL_EVAL_PASS"
    if row.get("load_status") == "PASS":
        return "LOAD_PASS"
    if row.get("evaluation_eligibility") == "ELIGIBLE":
        return "STATIC_PASS_LOAD_NOT_RUN"
    return "LOAD_REQUIRED"


def catalog(inventory: list[dict[str, Any]], config: dict[str, Any],
            evaluation_review: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a configurable cohort and a separate whole-inventory summary."""
    cohorts = config.get("cohorts")
    if not isinstance(cohorts, list) or not cohorts:
        raise ValueError("Catalog config needs nonempty cohorts")
    if len({item.get("label") for item in cohorts}) != len(cohorts):
        raise ValueError("Cohort labels must be unique")
    evaluated = set()
    if evaluation_review:
        if evaluation_review.get("status") != "PASS":
            raise ValueError("Evaluation review must have PASS status")
        evaluated = {row["checkpoint_id"] for row in evaluation_review["checkpoints"]}
    selected = []
    missing = []
    seen = set()
    for cohort in cohorts:
        label = cohort["label"]
        prefix = cohort["run_prefix"]
        rows = [row for row in inventory if _matches(str(row.get("run_id", "")), prefix)]
        if not cohort.get("nominal", False):
            rows = [row for row in rows
                    if row.get("shift_parameter") == config.get("shift_parameter") and
                       row.get("shift_value") == config.get("shift_value") and
                       row.get("adaptation_seed") == config.get("adaptation_seed")]
        if not rows:
            missing.append(dict(label=label, run_prefix=prefix,
                                status="NO_CHECKPOINT_IN_INVENTORY"))
        for row in rows:
            if row["checkpoint_id"] in seen:
                raise ValueError("Checkpoint selected by multiple cohort labels")
            seen.add(row["checkpoint_id"])
            selected.append(dict(label=label, checkpoint_id=row["checkpoint_id"],
                                 run_id=row["run_id"], logical_path=row["logical_path"],
                                 checkpoint_sha256=row["checkpoint_sha256"],
                                 parent_checkpoint_sha256=row.get("parent_checkpoint_sha256"),
                                 method=row.get("method"), optimizer=row.get("optimizer"),
                                 dynamics_objective=row.get("dynamics_objective"),
                                 q_objective=row.get("q_objective"),
                                 shift_parameter=row.get("shift_parameter"),
                                 shift_value=row.get("shift_value"),
                                 adaptation_seed=row.get("adaptation_seed"),
                                 environment_steps=row.get("environment_steps"),
                                 static_status=row.get("static_status"),
                                 load_status=row.get("load_status"),
                                 run_completion_status=row.get("run_completion_status"),
                                 evaluation_eligibility=row.get("evaluation_eligibility"),
                                 selection_status=_status(row, evaluated),
                                 issues=row.get("issues", [])))
    selected.sort(key=lambda row: (next(i for i, item in enumerate(cohorts)
                                        if item["label"] == row["label"]),
                                   row["environment_steps"] if row["environment_steps"] is not None else -1,
                                   row["run_id"]))
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in inventory:
        families[str(row["run_id"]).split("/")[0]].append(row)
        runs[row["run_id"]].append(row)
    global_rows = [dict(family=name, unique_checkpoints=len(rows),
                        static_pass=sum(row.get("static_status") == "PASS" for row in rows),
                        static_unverified=sum(row.get("static_status") == "UNVERIFIED" for row in rows),
                        static_fail=sum(row.get("static_status") == "FAIL" for row in rows),
                        load_pass=sum(row.get("load_status") == "PASS" for row in rows))
                   for name, rows in sorted(families.items())]
    run_rows = [dict(run_id=name, family=name.split("/")[0],
                     unique_checkpoints=len(rows),
                     budgets=sorted({row["environment_steps"] for row in rows
                                     if isinstance(row.get("environment_steps"), int)}),
                     static_pass=sum(row.get("static_status") == "PASS" for row in rows),
                     load_required=sum(row.get("evaluation_eligibility") == "LOAD_REQUIRED"
                                       for row in rows))
                for name, rows in sorted(runs.items())]
    return dict(config=config, selected=selected, missing=missing,
                global_rows=global_rows, run_rows=run_rows,
                inventory_count=len(inventory), evaluated_count=len(evaluated))


def validate_selected_loads(report: dict[str, Any], source_inventory: list[dict[str, Any]],
                            reference_model: Path) -> list[dict[str, Any]]:
    """Validate selected server identities against byte-identical local files."""
    from .checkpoint_audit import _load, sha256

    reference_model = reference_model.resolve(strict=True)
    reference_sha = sha256(reference_model)
    candidates: dict[str, list[Path]] = defaultdict(list)
    for row in source_inventory:
        path = Path(row["resolved_path"])
        if path.is_file():
            candidates[row["checkpoint_sha256"]].append(path)
    results = []
    for row in report["selected"]:
        expected = row["checkpoint_sha256"]
        paths = candidates.get(expected, [])
        source = paths[0] if paths else None
        parent = row.get("parent_checkpoint_sha256")
        parent_status = ("NOMINAL_REFERENCE" if row.get("method") == "nominal" else
                         "MATCH" if parent == reference_sha else
                         "UNVERIFIED" if parent is None else "MISMATCH")
        if source is None:
            load_status, issues = "NOT_RUN", ["LOCAL_SOURCE_NOT_FOUND"]
        elif sha256(source) != expected:
            load_status, issues = "FAIL", ["LOCAL_SOURCE_HASH_MISMATCH"]
        elif parent_status == "MISMATCH":
            load_status, issues = "NOT_RUN", ["NOMINAL_PARENT_MISMATCH"]
        else:
            load_status, issues = _load(source, allow_legacy_pickle=False,
                                        reference_model=reference_model,
                                        method=row.get("method"),
                                        expect_identical=row.get("environment_steps") == 0 and
                                                         row.get("method") != "nominal")
        result = dict(checkpoint_id=row["checkpoint_id"], label=row["label"],
                      environment_steps=row["environment_steps"],
                      checkpoint_sha256=expected,
                      local_source_path=str(source) if source else None,
                      nominal_reference_sha256=reference_sha,
                      parent_status=parent_status, load_status=load_status,
                      load_issues=issues)
        results.append(result)
        row["catalog_load_status"] = load_status
        row["catalog_parent_status"] = parent_status
        row["local_source_path"] = result["local_source_path"]
        row["selection_status"] = ("FAIL" if load_status == "FAIL" else
                                    "REAL_EVAL_PASS" if row["selection_status"] == "REAL_EVAL_PASS" else
                                    "LOAD_PASS" if load_status == "PASS" else
                                    row["selection_status"])
    report["load_validation"] = results
    return results


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict))
                             else value for key, value in row.items()})


def _svg_matrix(report: dict[str, Any], output: Path) -> None:
    cohorts = report["config"]["cohorts"]
    budgets = sorted({row["environment_steps"] for row in report["selected"]
                      if isinstance(row["environment_steps"], int)})
    cells: dict[tuple[str, int], list[str]] = defaultdict(list)
    for row in report["selected"]:
        if isinstance(row["environment_steps"], int):
            cells[row["label"], row["environment_steps"]].append(row["selection_status"])
    colors = dict(REAL_EVAL_PASS="#3169a8", LOAD_PASS="#29805b",
                  STATIC_PASS_LOAD_NOT_RUN="#84bd8c", LOAD_REQUIRED="#e5a64c",
                  FAIL="#ba4b47")
    width = max(820, 270 + 78 * len(budgets))
    height = 130 + 37 * len(cohorts)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="20" y="25" font-size="18">Selected checkpoint coverage</text>',
             '<text x="20" y="48" font-size="11">Cells count existing snapshots; blank cells are not assumed failed or expected.</text>']
    for j, budget in enumerate(budgets):
        lines.append(f'<text x="{280 + j * 78}" y="88" font-size="11" '
                     f'text-anchor="middle">{budget}</text>')
    for i, cohort in enumerate(cohorts):
        y = 102 + i * 37
        label = cohort["label"]
        lines.append(f'<text x="20" y="{y + 20}" font-size="12">{escape(label)}</text>')
        for j, budget in enumerate(budgets):
            statuses = cells.get((label, budget), [])
            status = ("FAIL" if "FAIL" in statuses else
                      "REAL_EVAL_PASS" if "REAL_EVAL_PASS" in statuses else
                      "LOAD_PASS" if "LOAD_PASS" in statuses else
                      "STATIC_PASS_LOAD_NOT_RUN" if "STATIC_PASS_LOAD_NOT_RUN" in statuses else
                      "LOAD_REQUIRED") if statuses else None
            x = 249 + j * 78
            lines.append(f'<rect x="{x}" y="{y}" width="61" height="29" '
                         f'fill="{colors.get(status, "#eee")}"/>')
            if statuses:
                lines.append(f'<text x="{x + 30}" y="{y + 20}" font-size="12" '
                             f'text-anchor="middle">{len(statuses)}</text>')
    legend = ("Blue: real evaluation passed | Dark green: load passed | Light green: "
              "static pass, load not run | Orange: load required | Gray: no file")
    lines.append(f'<text x="20" y="{height - 12}" font-size="11">{escape(legend)}</text>')
    lines.append('</svg>')
    output.write_text("\n".join(lines) + "\n")


def _svg_global(rows: list[dict[str, Any]], output: Path) -> None:
    maximum = max((row["unique_checkpoints"] for row in rows), default=1)
    height = 75 + 38 * len(rows)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="830" height="{height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="20" y="25" font-size="18">Whole inventory by folder family</text>',
             '<text x="20" y="43" font-size="11">Unique checkpoint files; historical runs and alternate cohorts remain separate.</text>']
    for i, row in enumerate(rows):
        y = 58 + i * 38
        scale = 490 / maximum
        passed = row["static_pass"] * scale
        unverified = row["static_unverified"] * scale
        failed = row["static_fail"] * scale
        lines.append(f'<text x="20" y="{y + 20}" font-size="11">{escape(row["family"])}</text>')
        lines.append(f'<rect x="305" y="{y}" width="{passed:.2f}" height="25" fill="#84bd8c"/>')
        lines.append(f'<rect x="{305 + passed:.2f}" y="{y}" width="{unverified:.2f}" '
                     f'height="25" fill="#e5a64c"/>')
        lines.append(f'<rect x="{305 + passed + unverified:.2f}" y="{y}" '
                     f'width="{failed:.2f}" height="25" fill="#ba4b47"/>')
        lines.append(f'<text x="{305 + passed + unverified + failed + 6:.2f}" y="{y + 18}" '
                     f'font-size="11">{row["unique_checkpoints"]}</text>')
    lines.append('</svg>')
    output.write_text("\n".join(lines) + "\n")


def write_catalog(report: dict[str, Any], output: Path, inventory_path: Path,
                  config_path: Path, evaluation_review_path: Path | None = None,
                  source_inventory_path: Path | None = None) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(dict(
        inventory_sha256=_sha(inventory_path), config_sha256=_sha(config_path),
        evaluation_review_sha256=_sha(evaluation_review_path) if evaluation_review_path else None,
        local_source_inventory_sha256=_sha(source_inventory_path) if source_inventory_path else None,
        selection=report["config"]), indent=2) + "\n")
    for filename, key in (("cohort_checkpoints.csv", "selected"),
                          ("whole_inventory_by_family.csv", "global_rows"),
                          ("all_runs.csv", "run_rows")):
        rows = report[key]
        _write_csv(output / filename, rows, list(rows[0]) if rows else [])
    _write_csv(output / "unavailable_cohorts.csv", report["missing"],
               ["label", "run_prefix", "status"])
    if "load_validation" in report:
        rows = report["load_validation"]
        _write_csv(output / "load_validation.csv", rows, list(rows[0]) if rows else [])
        (output / "load_validation.json").write_text(json.dumps(rows, indent=2) + "\n")
    _svg_matrix(report, output / "cohort_coverage.svg")
    _svg_global(report["global_rows"], output / "whole_inventory.svg")
    by_status = Counter(row["selection_status"] for row in report["selected"])
    load_summary = ("Targeted load validation: " + json.dumps(dict(sorted(Counter(
        row["load_status"] for row in report["load_validation"]).items()))) + "\n\n"
        if "load_validation" in report else "")
    (output / "summary.md").write_text(
        "# Checkpoint evaluation catalog\n\n"
        f"Whole inventory: {report['inventory_count']} unique checkpoints.\n\n"
        f"Selected cohort: {len(report['selected'])} snapshots in "
        f"{len(report['config']['cohorts']) - len(report['missing'])} listed runs.\n\n"
        "Selection statuses: " + json.dumps(dict(sorted(by_status.items()))) + "\n\n"
        + load_summary + f"Unavailable listed runs: {len(report['missing'])}.\n\n"
        "A missing cell is an absent inventory file, not a failed or expected training snapshot. "
        "Static PASS, model load PASS, and real evaluation PASS are distinct states. "
        "The evaluation evidence applies only to its recorded protocol.\n")

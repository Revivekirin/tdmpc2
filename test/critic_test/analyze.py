"""Offline E01–E03 analysis of measured, provenance-tagged paired records."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .common.metrics import calibration, candidate_ranking, shift_recovery

OUT = Path(__file__).parent / "outputs"
REQUIRED = ("experiment_id", "condition_id", "shift_type", "shift_ratio",
            "adaptation_seed", "evaluation_seed", "trajectory_id", "snapshot_id",
            "checkpoint_id", "reference_policy", "reference_objective", "reference_horizon",
            "method", "evaluation_mode", "q_online", "q_reference", "checkpoint_sha256", "bank_sha256")


def _rows(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(REQUIRED) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing measured fields: {sorted(missing)}")
        records = list(reader)
    if not records:
        raise ValueError("No measured records")
    for row in records:
        for field in REQUIRED:
            if not row[field]:
                raise ValueError(f"Missing provenance or measurement: {field}")
        for field in ("q_online", "q_reference", "shift_ratio", "reference_horizon"):
            float(row[field])
        if row["evaluation_mode"] not in ("native", "matched_state"):
            raise ValueError("Unknown evaluation mode")
    return records


def _save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        # Clear a prior result instead of silently reusing stale measurements.
        path.write_text("")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run(path, *, output_root=OUT):
    records = _rows(Path(path))
    groups = defaultdict(list)
    for row in records:
        key = tuple(row[k] for k in ("condition_id", "shift_type", "shift_ratio", "evaluation_mode",
                "adaptation_seed", "evaluation_seed", "checkpoint_id", "reference_policy",
                "reference_objective", "reference_horizon", "method"))
        groups[key].append(row)
    summaries = []
    for key, rows in groups.items():
        pred = [float(r["q_online"]) for r in rows]
        ref = [float(r["q_reference"]) for r in rows]
        result = dict(zip(("condition_id", "shift_type", "shift_ratio", "evaluation_mode", "adaptation_seed",
                     "evaluation_seed", "checkpoint_id", "reference_policy", "reference_objective",
                     "reference_horizon", "method"), key))
        result.update(calibration(pred, ref))
        result["snapshot_ids"] = ";".join(sorted({r["snapshot_id"] for r in rows}))
        if all(r.get("candidate_set_id") for r in rows):
            result.update(candidate_ranking(pred, ref, [r["candidate_set_id"] for r in rows]))
        summaries.append(result)
    metric_root = Path(output_root)/"metrics"
    metric_root.mkdir(parents=True, exist_ok=True)
    _save_csv(metric_root/"nominal_calibration.csv", [r for r in summaries if float(r["shift_ratio"]) == 1])
    _save_csv(metric_root/"output_distribution.csv", summaries)
    # E02 requires explicitly paired identity and reference objective. A
    # nominal group is never silently substituted from a different state bank.
    by_pair = defaultdict(dict)
    nominal = {}
    for row in summaries:
        common = tuple(row[k] for k in ("adaptation_seed", "evaluation_seed", "reference_policy",
                                         "reference_objective", "reference_horizon", "evaluation_mode"))
        if float(row["shift_ratio"]) == 1 and row["method"] == "frozen":
            if common in nominal:
                raise ValueError("Ambiguous nominal baseline for a seed/reference cohort")
            nominal[common] = row
        key = common + (row["shift_type"],)
        by_pair[key][(row["shift_ratio"], row["method"])] = row
    shifts = []
    for key, cohort in by_pair.items():
        baseline = nominal.get(key[:-1])
        if not baseline:
            continue
        for (ratio, method), frozen in cohort.items():
            if method != "frozen" or float(ratio) == 1:
                continue
            for adaptation in ("d1", "dh", "dq1", "dqh"):
                adapted = cohort.get((ratio, adaptation))
                if adapted:
                    if key[-2] == "matched_state" and not (baseline["snapshot_ids"] == frozen["snapshot_ids"] == adapted["snapshot_ids"]):
                        continue
                    shifts.append({"shift_type": key[-1], "shift_ratio": ratio, "evaluation_mode": key[-2],
                                   "adaptation_seed": key[0], "evaluation_seed": key[1],
                                   "reference_policy": key[2], "reference_objective": key[3],
                                   "reference_horizon": key[4], "method": adaptation,
                                   "nominal_mae": baseline["mae"], "shifted_mae": frozen["mae"],
                                   "adapted_mae": adapted["mae"],
                                   **shift_recovery(baseline["mae"], frozen["mae"], adapted["mae"])})
    _save_csv(metric_root/"shift_discrepancy.csv", shifts)
    status = {"E01": "pilot_descriptive" if any(float(r["shift_ratio"]) == 1 for r in summaries) else "not_evaluated",
              "E02": "pilot_descriptive" if shifts else "not_evaluated",
              "E03": "partial_descriptive" if summaries else "not_evaluated"}
    (metric_root/"experiment_status.json").write_text(json.dumps({"status": status,
        "limitations": ["Rows are descriptive; condition/adaptation seed is the inference unit.",
                        "Correlations and calibration regression are undefined for fewer than three paired states.",
                        "E02 comparison requires matched snapshots and reference provenance beyond CSV field equality."]}, indent=2)+"\n")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(run(args.records, output_root=args.output_root), sort_keys=True))

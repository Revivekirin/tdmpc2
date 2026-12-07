#!/usr/bin/env python3
"""Plot measured coverage from a saved evaluation plan and audit inventory."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from research.dynamics_shift.coverage_plot import render_coverage, render_control_summary
from research.dynamics_shift.evaluation_plan import load_inventory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inventory", type=Path,
                        help="Relocated audit inventory; its SHA-256 must match audit_reference.json")
    parser.add_argument("--optimizer-map", type=Path,
                        help="Measured optimizer_step_mapping.csv for additional optimizer-axis figures")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}")
    reference = json.loads((args.input_dir / "audit_reference.json").read_text())
    inventory_path = args.inventory or Path(reference["inventory"])
    if hashlib.sha256(inventory_path.read_bytes()).hexdigest() != reference["inventory_sha256"]:
        parser.error("Inventory SHA-256 differs from the evaluation audit reference")
    rows = load_inventory(inventory_path)
    render_coverage(rows, args.output_dir)
    optimizer = {}
    if args.optimizer_map:
        with args.optimizer_map.open(newline="") as stream:
            for item in csv.DictReader(stream):
                optimizer[item["label"], item["environment_steps"]] = item

    def optimizer_rows(rows, field):
        result = []
        for item in rows:
            counter = item.get("optimizer_steps") if field == "dynamics_optimizer_steps" else None
            if counter in (None, ""):
                counter = optimizer.get((item["method"], item["environment_steps"]), {}).get(field)
            if counter not in (None, ""):
                result.append(dict(item, **{field: counter}))
        return result

    control = args.input_dir / "tables/control_summary.csv"
    if control.is_file() and control.stat().st_size:
        with control.open(newline="") as stream:
            rows = [dict(row, evaluation_environment=(
                row["comparison_group"] + " / " + row["evaluation_environment"]))
                    for row in csv.DictReader(stream)]
        render_control_summary(rows, args.output_dir)
        if optimizer or any(row.get("optimizer_steps") not in (None, "") for row in rows):
            for field, stem, label in (("dynamics_optimizer_steps", "dynamics-optimizer-", "Dynamics optimizer steps"),
                                       ("joint_optimizer_steps", "joint-optimizer-", "Joint optimizer steps")):
                mapped = optimizer_rows(rows, field)
                if mapped:
                    render_control_summary(mapped, args.output_dir, stem_prefix=stem,
                                           x_field=field, x_label=label)
    prediction = args.input_dir / "tables/prediction_summary.csv"
    if prediction.is_file() and prediction.stat().st_size:
        with prediction.open(newline="") as stream:
            rows = [dict(row, evaluation_environment=(
                row["comparison_group"] + " / " + row["bank_condition"] +
                " / H" + row["horizon"]),
                mean_return=row["mean_latent_mse"]) for row in csv.DictReader(stream)]
        render_control_summary(rows, args.output_dir, title="Measured latent prediction error",
                               y_label="Mean latent MSE", stem_prefix="prediction-",
                               y_min_zero=True)
        if optimizer or any(row.get("optimizer_steps") not in (None, "") for row in rows):
            for field, stem, label in (("dynamics_optimizer_steps", "dynamics-optimizer-prediction-", "Dynamics optimizer steps"),
                                       ("joint_optimizer_steps", "joint-optimizer-prediction-", "Joint optimizer steps")):
                mapped = optimizer_rows(rows, field)
                if mapped:
                    render_control_summary(mapped, args.output_dir,
                                           title="Measured latent prediction error",
                                           y_label="Mean latent MSE", stem_prefix=stem,
                                           y_min_zero=True, x_field=field, x_label=label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

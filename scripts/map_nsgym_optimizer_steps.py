#!/usr/bin/env python3
"""Export observed optimizer counters for a validated local checkpoint catalog."""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from research.dynamics_shift.trajectory_provenance import (
    optimizer_step_rows, render_optimizer_steps, training_loss_rows, render_training_loss,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Output directory already exists")
    with args.catalog.open(newline="") as stream:
        catalog = list(csv.DictReader(stream))
    rows = optimizer_step_rows(catalog)
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "optimizer_step_mapping.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "manifest.json").write_text(json.dumps(dict(
        source_catalog=str(args.catalog.resolve()),
        checkpoint_count=len(rows),
        recorded_count=sum(row["counter_status"] in ("RECORDED", "ZERO_STEP_VALIDATED")
                           for row in rows)), indent=2) + "\n")
    render_optimizer_steps(rows, args.output_dir / "optimizer_steps_vs_environment_steps.svg")
    losses = training_loss_rows(catalog)
    with (args.output_dir / "adam_sam_training_loss.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(losses[0]))
        writer.writeheader()
        writer.writerows(losses)
    for family in ("D1", "DQ1"):
        render_training_loss(losses, args.output_dir / f"{family.lower()}_adam_sam_training_loss.svg",
                             family)
    print(json.dumps({"checkpoint_count": len(rows),
                      "by_status": {status: sum(row["counter_status"] == status for row in rows)
                                    for status in sorted({row["counter_status"] for row in rows})}},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

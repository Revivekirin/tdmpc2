#!/usr/bin/env python3
"""Create a checkpoint evaluation list and measured coverage figures."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.checkpoint_catalog import catalog, validate_selected_loads, write_catalog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--evaluation-review", type=Path)
    parser.add_argument("--local-source-inventory", type=Path,
                        help="Local audit inventory containing byte-identical checkpoint sources.")
    parser.add_argument("--reference-model", type=Path,
                        help="Nominal model.pt for strict selected-checkpoint load validation.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    config = json.loads(args.config.read_text())
    evidence = json.loads(args.evaluation_review.read_text()) if args.evaluation_review else None
    result = catalog(inventory, config, evidence)
    if bool(args.local_source_inventory) != bool(args.reference_model):
        parser.error("Load validation requires both --local-source-inventory and --reference-model")
    if args.local_source_inventory:
        sources = json.loads(args.local_source_inventory.read_text())
        validate_selected_loads(result, sources, args.reference_model)
    write_catalog(result, args.output_dir, args.inventory, args.config, args.evaluation_review,
                  args.local_source_inventory)
    print(json.dumps(dict(inventory_count=result["inventory_count"],
                          selected_snapshots=len(result["selected"]),
                          unavailable_cohorts=len(result["missing"]),
                          load_statuses=dict(Counter(
                              row["load_status"] for row in result.get("load_validation", [])))), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

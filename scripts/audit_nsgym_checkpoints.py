#!/usr/bin/env python3
"""Inventory historical NS-Gym checkpoints without changing source results."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from research.dynamics_shift.checkpoint_audit import audit, sha256, write_inventory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validate-load", action="store_true")
    parser.add_argument("--allow-legacy-pickle", action="store_true",
                        help="Only for checkpoints you trust; permits pickle execution.")
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--reference-model", type=Path,
                        help="Trusted nominal model.pt for strict schema and frozen-module comparison.")
    args = parser.parse_args()
    if args.allow_legacy_pickle and not args.validate_load:
        parser.error("--allow-legacy-pickle requires --validate-load")
    if args.reference_model and not args.validate_load:
        parser.error("--reference-model requires --validate-load")
    if args.reference_model:
        metadata = args.reference_model.parent / "metadata.json"
        if not args.reference_model.is_file() or not metadata.is_file():
            parser.error("--reference-model requires model.pt and adjacent metadata.json")
        expected = json.loads(metadata.read_text()).get("model_sha256")
        if sha256(args.reference_model) != expected:
            parser.error("Reference model hash differs from metadata")
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = audit(args.results_root, validate_load=args.validate_load,
                   allow_legacy_pickle=args.allow_legacy_pickle, audit_revision=revision,
                   reference_model=args.reference_model)
    write_inventory(report, args.output_dir)
    print(json.dumps(report["summary"], indent=2))
    failed = report["summary"]["by_status"].get("FAIL", 0) + (
        report["summary"]["by_load_status"].get("FAIL", 0))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

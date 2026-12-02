"""Thin CPU-only entrypoint for the completed online objective-matrix study."""
from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/nsgym"))
    parser.add_argument("--output", type=Path, default=Path("audits/research/phase0_d/study_report_final/online_2x2"))
    parser.add_argument("--verify-only", action="store_true", help="Audit inputs without writing output")
    args = parser.parse_args()
    module = runpy.run_path(str(Path(__file__).resolve().parents[3] /
                                "tdmpc2/research/dynamics_shift/reporting/online_matrix.py"))
    result = module["aggregate"](args.root, args.output, verify_only=args.verify_only)
    print(json.dumps({key: result[key] for key in ("status", "training_streams", "control_rows",
                                                  "prediction_rows", "snapshot_bytes_verified")}, indent=2))


if __name__ == "__main__":
    main()

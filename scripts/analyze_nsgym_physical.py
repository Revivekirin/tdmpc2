#!/usr/bin/env python3
"""Replot existing physical severity summaries without simulator access."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.physical_existing import existing_profile, write_profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows, provenance = existing_profile(args.reference_root)
    write_profile(rows, provenance, args.output_dir)
    print(json.dumps(dict(common_conditions=len(rows), output=str(args.output_dir)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

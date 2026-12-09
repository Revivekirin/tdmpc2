#!/usr/bin/env python3
"""Integrate saved P4-A/B, P5-A and P3 results without GPU work."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))

from research.dynamics_shift.p4c1_analysis import run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p4a", type=Path, required=True)
    parser.add_argument("--p4b", type=Path, required=True)
    parser.add_argument("--p5a", type=Path, required=True)
    parser.add_argument("--p3-root", type=Path, action="append", required=True,
                        help="Repeat for e234-v2 and e234-v3 to include reused runs")
    parser.add_argument("--physical-profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    a = parser.parse_args()
    manifest = run(a.p4a, a.p4b, a.p5a, a.p3_root, a.physical_profile, a.output_dir)
    print(json.dumps({"output_dir": str(a.output_dir.resolve()), "rows": manifest["output_rows"],
                      "figures": manifest["figure_count"]}, indent=2))


if __name__ == "__main__":
    main()

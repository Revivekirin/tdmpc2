"""Independent stage entry point. Fails closed until Phase 0 is validated."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from . import phase0
from .audit import OUT, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke", "pilot", "full"))
    args = parser.parse_args()
    result = phase0.run()
    if args.stage == "smoke":
        test = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s",
                               "test/critic_test/unit_tests", "-v"], cwd=ROOT)
        status = {"stage": "smoke", "unit_tests": "PASS" if test.returncode == 0 else "FAIL",
                  "phase0": result["phase0_status"], "pilot": "NOT_RUN", "full": "NOT_RUN"}
        (OUT/"metrics/experiment_status.json").write_text(json.dumps(status, indent=2)+"\n")
        return test.returncode
    print(f"{args.stage.upper()} BLOCKED: Phase 0 runtime parity and snapshot validation have not passed; execution backend is pending.", file=sys.stderr)
    if result["blockers"]:
        print("Missing: " + "; ".join(result["blockers"]), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

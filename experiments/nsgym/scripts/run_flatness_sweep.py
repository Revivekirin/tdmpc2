#!/usr/bin/env python3
"""Bounded HalfCheetah loss-only sweep; never starts a simulator or training."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evaluate_flatness import main as evaluate_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominal", type=Path, required=True)
    parser.add_argument("--snapshot", nargs=2, action="append", metavar=("SEED", "PATH"),
                        required=True, help="Exactly the three Dynamics-only final snapshots")
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--calibration-seed", type=int, default=43000001)
    parser.add_argument("--heldout-seed", type=int, action="append",
                        help="Repeat; default 43000002..43000006")
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-existing", action="store_true",
                        help="Finish reporting an interrupted sweep without rerunning measurements")
    args = parser.parse_args()
    snapshots = {int(seed): path for seed, path in args.snapshot}
    if len(snapshots) != 3 or sorted(snapshots) != [42000001, 42000002, 42000003]:
        parser.error("Require distinct Dynamics-only seeds 42000001, 42000002, 42000003")
    heldout = args.heldout_seed or list(range(43000002, 43000007))
    if len(heldout) != len(set(heldout)) or args.calibration_seed in heldout:
        parser.error("Calibration and held-out seeds must be disjoint")
    if args.output.exists() and not args.report_existing:
        parser.error("Output already exists")
    conditions = {"nominal": 2, "shifted": 5}  # Verified frozen manifest: damping 1.0 and 2.0.
    def bank(condition, seed):
        path = args.bank_root / f"condition-{conditions[condition]:02d}-seed-{seed}.npz"
        if not path.is_file():
            parser.error(f"Missing bank: {path}")
        from research.dynamics_shift.checkpoints import file_sha256
        return path, file_sha256(path)

    if args.report_existing:
        if not args.output.is_dir() or (args.output / "completion.json").exists():
            parser.error("Require an incomplete existing sweep directory")
        completed = json.loads((args.output / "progress.json").read_text())
        expected = [dict(model=model, calibration=condition,
                         directory=f"{model}_cal_{condition}")
                    for model in ["frozen", *[f"dynamics_only_{seed}" for seed in sorted(snapshots)]]
                    for condition in conditions]
        if completed != expected:
            parser.error("Existing progress does not match the complete requested sweep")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        completed = []
    if not args.report_existing:
        for model_label, snapshot in [("frozen", None), *[(f"dynamics_only_{seed}", snapshots[seed])
                                                        for seed in sorted(snapshots)]]:
            for calibration_condition in conditions:
                calibration_path, calibration_sha = bank(calibration_condition, args.calibration_seed)
                run_label = f"{model_label}_cal_{calibration_condition}"
                invocation = ["--nominal", str(args.nominal),
                    "--calibration-bank", str(calibration_path), calibration_sha,
                    "--radius", "0", "--radius", "0.001", "--radius", "0.003",
                    "--radius", "0.01", "--directions", str(args.directions),
                    "--starts", str(args.starts), "--steps", str(args.steps),
                    "--seed", str(args.seed), "--output", str(args.output / run_label)]
                if snapshot is not None:
                    invocation += ["--snapshot", str(snapshot)]
                for condition in conditions:
                    for seed in heldout:
                        path, digest = bank(condition, seed)
                        invocation += ["--bank", f"{condition}_{seed}", str(path), digest]
                evaluate_one(invocation)
                completed.append(dict(model=model_label, calibration=calibration_condition,
                                      directory=run_label))
                (args.output / "progress.json").write_text(json.dumps(completed, indent=2) + "\n")
    from research.dynamics_shift.reporting.flatness import build_report
    from research.dynamics_shift.checkpoints import file_sha256
    report = build_report(args.output, completed)
    (args.output / "completion.json").write_text(json.dumps(dict(status="PASS",
        task="nsgym-halfcheetah", radii=[0, .001, .003, .01],
        calibration_seed=args.calibration_seed, heldout_seeds=heldout,
        directions=args.directions, starts=args.starts, steps=args.steps,
        perturbation_seed=args.seed, runs=completed, report=report,
        reporting_source_sha256=file_sha256(ROOT / "tdmpc2/research/dynamics_shift/reporting/flatness.py"),
        sweep_source_sha256=file_sha256(Path(__file__))), indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate paired raw-Euclidean predictor sharpness on one frozen bank."""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "tdmpc2"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--method", choices=("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM"), required=True)
    parser.add_argument("--parameter", choices=("bthigh_damping", "torso_mass"), required=True)
    parser.add_argument("--evaluation-severity", type=float, choices=(1., 1.25, 1.5, 2.), required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--bank-seed", type=int, default=43000001)
    parser.add_argument("--radii", type=float, nargs="+", default=[0.001, 0.01])
    parser.add_argument("--starts", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    from tdmpc2.research.dynamics_shift.checkpoints import file_sha256, load_checkpoint
    from tdmpc2.research.dynamics_shift.sharpness_evaluation import measure
    loaded = load_checkpoint(args.checkpoint, args.snapshot,
        expected_task="nsgym-halfcheetah", expected_action_dim=6)
    identity = loaded.descriptor.adaptation_identity
    if (identity["parameter"] != args.parameter or float(identity["severity"]) != 1.5 or
            identity["adaptation_seed"] not in (42000001, 42000002, 42000003) or
            loaded.descriptor.transitions != 3000):
        raise ValueError("Wrong training identity or snapshot budget")
    expected_strategy = "sam_adam" if args.method.endswith("SAM") else "adam"
    if loaded.descriptor.adaptation_configuration.get("predictor_update_strategy", "adam") != expected_strategy:
        raise ValueError("Method/strategy mismatch")
    index_path = args.bank_root / "dataset_index.json"
    index = json.loads(index_path.read_text())
    matches = [entry for entry in index if entry["condition"]["parameter"] == args.parameter
        and float(entry["condition"]["severity"]) == args.evaluation_severity
        and int(entry["seed"]) == args.bank_seed]
    if len(matches) != 1 or matches[0]["source"] != "closed_loop_frozen" or matches[0]["condition"]["schedule"] != "fixed":
        raise ValueError("Expected exactly one matched frozen evaluation bank")
    entry = matches[0]
    bank = args.bank_root / entry["file"]
    if file_sha256(bank) != entry["sha256"]:
        raise ValueError("Bank hash differs")
    model = loaded.model.to(args.device)
    model.eval()
    rows = measure(model, bank, entry["sha256"], args.radii,
        seed=17, starts=args.starts, steps=args.steps)
    for row in rows:
        row.update(method=args.method, training_parameter=args.parameter,
            training_severity=1.5, adaptation_seed=identity["adaptation_seed"],
            checkpoint_sha256=loaded.descriptor.source_sha256,
            evaluation_severity=args.evaluation_severity, bank_seed=args.bank_seed,
            bank_sha256=entry["sha256"])
    args.output.mkdir(parents=True)
    with (args.output / "sharpness.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (args.output / "manifest.json").write_text(json.dumps(dict(status="PASS", rows=len(rows),
        model_unchanged=True, snapshot_sha256=loaded.descriptor.source_sha256,
        bank_sha256=entry["sha256"], result_sha256=file_sha256(args.output / "sharpness.csv"),
        sam_training_radius_is_not_evaluation_radius=True), indent=2) + "\n")
    print("PASS", args.output, flush=True)


if __name__ == "__main__":
    main()

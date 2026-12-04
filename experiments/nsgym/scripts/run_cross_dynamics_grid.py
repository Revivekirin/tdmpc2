#!/usr/bin/env python3
"""Run a registered pilot or full read-only cross-physics evaluation matrix."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from audit_cross_dynamics_inputs import file_sha256


def select_entries(entries, phase, shard_count, shard_index):
    if not 1 <= shard_count <= 24 or not 0 <= shard_index < shard_count:
        raise ValueError("Require 1 <= shard_count <= 24 and 0 <= shard_index < shard_count")
    if phase == "pilot":
        if (shard_count, shard_index) != (1, 0):
            raise ValueError("The registered pilot must run as one complete gate")
        return [row for row in entries if row["training_parameter"] == "bthigh_damping"
                and row["adaptation_seed"] == "42000001"]
    if phase == "full":
        return [row for index, row in enumerate(entries) if index % shard_count == shard_index]
    raise ValueError("Unknown evaluation phase")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    parser.add_argument("--results", type=Path, default=Path("results/nsgym"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    inventory_path = args.output_root / "checkpoint_inventory.csv"
    manifest = json.loads((args.output_root / "manifest.json").read_text())
    if manifest["gate_A"] != "PASS" or file_sha256(inventory_path) != manifest["inventory_sha256"]:
        raise ValueError("Input audit missing or inventory changed")
    with inventory_path.open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    if len(entries) != 24:
        raise ValueError("Expected 24 verified adaptive checkpoints")
    if args.phase == "full":
        pilot_root = args.output_root / "cross_dynamics/pilot"
        pilot = list(pilot_root.rglob("manifest.json"))
        probes = list((args.output_root / "value_reliability/pilot").rglob("manifest.json"))
        sharp = list((args.output_root / "sharpness/pilot").rglob("manifest.json"))
        if (len(pilot), len(probes), len(sharp)) != (12, 12, 4) or any(
                json.loads(path.read_text())["status"] != "PASS" for path in pilot + probes + sharp):
            raise ValueError("Complete cross-return, fixed-state and sharpness pilot before full evaluation")
    phase_root = args.output_root / "cross_dynamics" / args.phase
    checkpoint = args.results / "nominal-server4-20261108-nohup-01/checkpoint-000750000"
    severities = (1.25, 1.5, 2.) if args.phase == "pilot" else (1., 1.25, 1.5, 2.)
    seeds = 3 if args.phase == "pilot" else 20
    selected = select_entries(entries, args.phase, args.shard_count, args.shard_index)
    for row in selected:
        snapshot = Path(row["snapshot_path"])
        if file_sha256(snapshot) != row["snapshot_sha256"]:
            raise ValueError(f"Checkpoint changed: {snapshot}")
        for severity in severities:
            name = f"{row['method'].lower()}-{row['training_parameter']}-train1.5-adapt{row['adaptation_seed']}-eval{severity:g}"
            target = phase_root / name
            if target.exists():
                status = json.loads((target / "manifest.json").read_text())
                if status["status"] != "PASS" or status["snapshot_sha256"] != row["snapshot_sha256"]:
                    raise ValueError(f"Existing result incomplete or mismatched: {target}")
                print("SKIP PASS", target, flush=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-u", str(Path(__file__).with_name("evaluate_cross_dynamics.py")),
                "--checkpoint", str(checkpoint), "--snapshot", str(snapshot),
                "--method", row["method"], "--training-parameter", row["training_parameter"],
                "--training-severity", "1.5", "--adaptation-seed", row["adaptation_seed"],
                "--evaluation-severity", str(severity), "--evaluation-seed-count", str(seeds),
                "--output", str(target)]
            print("START", " ".join(command), flush=True)
            subprocess.run(command, check=True)
    if args.phase == "pilot":
        for row in selected:
            snapshot = Path(row["snapshot_path"])
            if file_sha256(snapshot) != row["snapshot_sha256"]:
                raise ValueError(f"Checkpoint changed: {snapshot}")
            for severity in severities:
                stem = f"{row['method'].lower()}-{row['training_parameter']}-eval{severity:g}"
                target = args.output_root / "value_reliability/pilot" / stem
                if target.exists():
                    saved = json.loads((target / "manifest.json").read_text())
                    if saved["status"] != "PASS" or saved["snapshot_sha256"] != row["snapshot_sha256"]:
                        raise ValueError(f"Existing probe incomplete or mismatched: {target}")
                    print("SKIP PASS", target, flush=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-u", str(Path(__file__).with_name("evaluate_planning_probe.py")),
                    "--checkpoint", str(checkpoint), "--snapshot", str(snapshot),
                    "--method", row["method"], "--training-parameter", row["training_parameter"],
                    "--evaluation-severity", str(severity), "--output", str(target)]
                print("START", " ".join(command), flush=True)
                subprocess.run(command, check=True)
        for row in selected:
            target = args.output_root / "sharpness/pilot" / row["method"].lower()
            if target.exists():
                saved = json.loads((target / "manifest.json").read_text())
                if saved["status"] != "PASS" or saved["snapshot_sha256"] != row["snapshot_sha256"]:
                    raise ValueError(f"Existing sharpness result incomplete or mismatched: {target}")
                print("SKIP PASS", target, flush=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-u", str(Path(__file__).with_name("evaluate_cross_sharpness.py")),
                "--checkpoint", str(checkpoint), "--snapshot", row["snapshot_path"],
                "--method", row["method"], "--parameter", row["training_parameter"],
                "--evaluation-severity", "1.5", "--bank-root", str(args.results / "physical-severity-750k-v1/frozen"),
                "--radii", "0.001", "0.01", "--starts", "1", "--steps", "2", "--output", str(target)]
            print("START", " ".join(command), flush=True)
            subprocess.run(command, check=True)
    if args.phase == "pilot" or args.shard_count == 1:
        manifest["gate_D" if args.phase == "pilot" else "gate_E"] = "PASS"
        (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"PASS: {args.phase} adaptive grid complete", flush=True)
    else:
        print(f"PASS: full shard {args.shard_index}/{args.shard_count} complete", flush=True)


if __name__ == "__main__":
    main()

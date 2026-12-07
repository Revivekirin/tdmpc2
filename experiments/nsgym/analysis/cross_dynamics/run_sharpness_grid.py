#!/usr/bin/env python3
"""Measure matched final-checkpoint predictor sharpness without changing weights."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "experiments/nsgym/scripts"))
from audit_cross_dynamics_inputs import file_sha256

RADII = (0.001, 0.01)
BANK_SEEDS = (43000001, 43000002, 43000003)
SEVERITIES = (1.0, 1.5)


def cells(inventory):
    """Every registered checkpoint receives the same two severities and bank seeds."""
    return [(row, severity, bank_seed) for row in inventory
            for severity in SEVERITIES for bank_seed in BANK_SEEDS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/nsgym"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root_manifest = json.loads((args.output_root / "manifest.json").read_text())
    inventory_path = args.output_root / "checkpoint_inventory.csv"
    if (root_manifest.get("gate_A") != "PASS" or root_manifest.get("gate_D") != "PASS" or
            file_sha256(inventory_path) != root_manifest["inventory_sha256"]):
        raise ValueError("Verified inventory and sharpness pilot required")
    with inventory_path.open(newline="") as stream:
        inventory = list(csv.DictReader(stream))
    if (len(inventory) != 24 or
            {(r["method"], r["training_parameter"], int(r["adaptation_seed"]))
             for r in inventory} != {(m, p, s)
                for m in ("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
                for p in ("bthigh_damping", "torso_mass")
                for s in (42000001, 42000002, 42000003)}):
        raise ValueError("Expected the complete matched final-checkpoint inventory")
    index = json.loads((args.results / "physical-severity-750k-v1/frozen/dataset_index.json").read_text())
    bank_lookup = {}
    for entry in index:
        condition = entry["condition"]
        key = (condition["parameter"], float(condition["severity"]), int(entry["seed"]))
        if key[0] in ("bthigh_damping", "torso_mass") and key[1] in SEVERITIES and key[2] in BANK_SEEDS:
            if key in bank_lookup or entry["source"] != "closed_loop_frozen" or condition["schedule"] != "fixed":
                raise ValueError(f"Ambiguous or incompatible frozen bank: {key}")
            bank_lookup[key] = entry
    expected_banks = {(p, k, s) for p in ("bthigh_damping", "torso_mass")
                      for k in SEVERITIES for s in BANK_SEEDS}
    if set(bank_lookup) != expected_banks:
        raise ValueError("Nominal/same-shift bank coverage differs")
    work = cells(inventory)
    for number, (row, severity, bank_seed) in enumerate(work, 1):
        snapshot = Path(row["snapshot_path"])
        if file_sha256(snapshot) != row["snapshot_sha256"]:
            raise ValueError(f"Snapshot hash changed: {snapshot}")
        bank_entry = bank_lookup[row["training_parameter"], severity, bank_seed]
        bank_path = args.results / "physical-severity-750k-v1/frozen" / bank_entry["file"]
        if file_sha256(bank_path) != bank_entry["sha256"]:
            raise ValueError(f"Bank hash changed: {bank_path}")
        target = (args.output_root / "sharpness/matched_final" /
                  f"{row['method'].lower()}-{row['training_parameter']}-adapt{row['adaptation_seed']}"
                  f"-eval{severity:g}-bank{bank_seed}")
        if target.exists():
            manifest_path = target / "manifest.json"
            if not manifest_path.is_file():
                raise ValueError(f"Incomplete existing sharpness output: {target}")
            manifest = json.loads(manifest_path.read_text())
            if (manifest.get("status") != "PASS" or manifest.get("snapshot_sha256") != row["snapshot_sha256"] or
                    manifest.get("bank_sha256") != bank_entry["sha256"] or manifest.get("rows") != len(RADII) or
                    file_sha256(target / "sharpness.csv") != manifest.get("result_sha256")):
                raise ValueError(f"Existing sharpness result differs: {target}")
            with (target / "sharpness.csv").open(newline="") as stream:
                prior = list(csv.DictReader(stream))
            if (len(prior) != len(RADII) or
                    {float(item["evaluation_radius"]) for item in prior} != set(RADII) or
                    any(item["geometry"] != "raw_euclidean" or
                        int(item["starts"]) != 2 or int(item["ascent_steps"]) != 10 or
                        int(item["perturbation_seed"]) != 17 or
                        item["method"] != row["method"] or
                        int(item["adaptation_seed"]) != int(row["adaptation_seed"]) or
                        int(item["bank_seed"]) != bank_seed or
                        float(item["evaluation_severity"]) != severity for item in prior)):
                raise ValueError(f"Existing sharpness protocol differs: {target}")
            print(f"SKIP PASS {number}/{len(work)} {target}", flush=True)
            continue
        command = [sys.executable, "-u", str(ROOT / "experiments/nsgym/scripts/evaluate_cross_sharpness.py"),
                   "--checkpoint", str(args.results / "nominal-server4-20261108-nohup-01/checkpoint-000750000"),
                   "--snapshot", str(snapshot), "--method", row["method"],
                   "--parameter", row["training_parameter"], "--evaluation-severity", str(severity),
                   "--bank-root", str(args.results / "physical-severity-750k-v1/frozen"),
                   "--bank-seed", str(bank_seed), "--radii", *(str(r) for r in RADII),
                   "--starts", "2", "--steps", "10", "--device", args.device,
                   "--output", str(target)]
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"START {number}/{len(work)} {' '.join(command)}", flush=True)
        subprocess.run(command, check=True)
    print(f"PASS: {len(work)} matched final-checkpoint sharpness cells complete", flush=True)


if __name__ == "__main__":
    main()

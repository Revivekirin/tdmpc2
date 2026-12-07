#!/usr/bin/env python3
"""Audit and compare matched final-checkpoint predictor sharpness."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "experiments/nsgym/scripts"))
sys.path.append(str(ROOT / "tdmpc2"))
from audit_cross_dynamics_inputs import file_sha256
from run_sharpness_grid import BANK_SEEDS, RADII, SEVERITIES
from tdmpc2.research.dynamics_shift.cross_dynamics import paired_cluster_interval

METHODS = ("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
PARAMETERS = ("bthigh_damping", "torso_mass")
ADAPT = (42000001, 42000002, 42000003)
METRICS = ("base_loss", "finite_radius_loss_increase", "first_order_sharpness", "gradient_norm")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_metric(index, parameter, severity, radius, sam, adam, metric):
    """Pair by adaptation seed and frozen-bank seed before bootstrapping."""
    def matrix(method):
        return np.array([[float(index[parameter, severity, method, adapt, bank, radius][metric])
                          for bank in BANK_SEEDS] for adapt in ADAPT])
    return paired_cluster_interval(matrix(sam), matrix(adam))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root
    destination = root / "analysis/sharpness"
    if destination.exists():
        parser.error("Sharpness analysis output already exists")
    audit = json.loads((root / "manifest.json").read_text())
    inventory_path = root / "checkpoint_inventory.csv"
    if (audit.get("gate_A") != "PASS" or audit.get("gate_D") != "PASS" or
            audit.get("inventory_sha256") != file_sha256(inventory_path)):
        raise ValueError("Input audit, pilot, or checkpoint inventory differs")
    inventory_rows = read_csv(inventory_path)
    inventory = {(r["method"], r["training_parameter"], int(r["adaptation_seed"])): r
                 for r in inventory_rows}
    expected_inventory = {(m, p, a) for m in METHODS for p in PARAMETERS for a in ADAPT}
    if len(inventory_rows) != len(expected_inventory) or set(inventory) != expected_inventory:
        raise ValueError("Incomplete or duplicate checkpoint inventory")

    index = {}
    source_hashes = {}
    for path in sorted((root / "sharpness/matched_final").glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        result_path = path.parent / "sharpness.csv"
        if (manifest.get("status") != "PASS" or not manifest.get("model_unchanged") or
                file_sha256(result_path) != manifest.get("result_sha256")):
            raise ValueError(f"Incomplete or changed sharpness measurement: {path}")
        for row in read_csv(result_path):
            key = (row["training_parameter"], float(row["evaluation_severity"]), row["method"],
                   int(row["adaptation_seed"]), int(row["bank_seed"]), float(row["evaluation_radius"]))
            if key in index:
                raise ValueError(f"Duplicate sharpness row: {key}")
            parameter, severity, method, adapt, bank, radius = key
            registered = inventory.get((method, parameter, adapt))
            if (registered is None or row["checkpoint_sha256"] != registered["snapshot_sha256"] or
                    manifest["snapshot_sha256"] != registered["snapshot_sha256"] or
                    row["bank_sha256"] != manifest["bank_sha256"] or
                    row["geometry"] != "raw_euclidean" or row["inner_maximum"] != "estimated" or
                    int(row["starts"]) != 2 or int(row["ascent_steps"]) != 10 or
                    int(row["perturbation_seed"]) != 17 or
                    float(row["training_severity"]) != 1.5 or
                    any(float(row[name]) > radius + 1e-8 for name in
                        ("loss_perturbation_norm", "gradient_perturbation_norm")) or
                    any(not np.isfinite(float(row[name])) for name in METRICS)):
                raise ValueError(f"Sharpness provenance or numerical check failed: {path}")
            index[key] = row
        source_hashes[str(result_path)] = manifest["result_sha256"]
    expected = {(p, k, m, a, b, r) for p in PARAMETERS for k in SEVERITIES
                for m in METHODS for a in ADAPT for b in BANK_SEEDS for r in RADII}
    if set(index) != expected:
        raise ValueError(f"Sharpness matrix incomplete: missing {len(expected-set(index))}, "
                         f"extra {len(set(index)-expected)}")

    raw = [dict(index[key]) for key in sorted(index)]
    pairs = []
    summaries = []
    for parameter in PARAMETERS:
        for severity in SEVERITIES:
            for radius in RADII:
                for method in METHODS:
                    group = [index[parameter, severity, method, a, b, radius]
                             for a in ADAPT for b in BANK_SEEDS]
                    summaries.append(dict(parameter=parameter, evaluation_severity=severity,
                        evaluation_radius=radius, method=method,
                        bank_kind="nominal" if severity == 1. else "same_shift",
                        adaptation_seeds=len(ADAPT), frozen_bank_seeds=len(BANK_SEEDS),
                        **{f"mean_{metric}": float(np.mean([float(x[metric]) for x in group]))
                           for metric in METRICS}))
                for sam, adam in (("D-SAM", "D-Adam"), ("DQ-SAM", "DQ-Adam")):
                    for metric in METRICS:
                        interval = paired_metric(index, parameter, severity, radius, sam, adam, metric)
                        pairs.append(dict(parameter=parameter, evaluation_severity=severity,
                            evaluation_radius=radius, bank_kind="nominal" if severity == 1. else "same_shift",
                            sam=sam, adam=adam, metric=metric, **interval))

    destination.mkdir(parents=True)
    write_csv(destination / "raw_checkpoint_sharpness.csv", raw)
    write_csv(destination / "condition_method_summary.csv", summaries)
    write_csv(destination / "paired_sam_minus_adam.csv", pairs)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric, filename, label in (("finite_radius_loss_increase", "loss_increase.png", "SAM − Adam loss increase"),
                                    ("first_order_sharpness", "first_order_sharpness.png", "SAM − Adam gradient-norm squared")):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        for axis, (parameter, severity) in zip(axes.flat, [(p, k) for p in PARAMETERS for k in SEVERITIES]):
            for sam in ("D-SAM", "DQ-SAM"):
                selected = [r for r in pairs if r["parameter"] == parameter and
                            r["evaluation_severity"] == severity and r["sam"] == sam and r["metric"] == metric]
                selected.sort(key=lambda r: r["evaluation_radius"])
                x = [r["evaluation_radius"] for r in selected]
                axis.plot(x, [r["mean_difference"] for r in selected], marker="o", label=sam)
                axis.fill_between(x, [r["ci95_low"] for r in selected],
                                  [r["ci95_high"] for r in selected], alpha=.15)
            axis.axhline(0, color="black", linewidth=.8)
            axis.set(title=f"{parameter}, {'nominal' if severity == 1. else 'train ×1.5'}",
                     xlabel="Raw Euclidean evaluation radius", ylabel=label)
        axes[0, 0].legend()
        fig.tight_layout()
        fig.savefig(destination / filename, dpi=180)
        plt.close(fig)
    (destination / "manifest.json").write_text(json.dumps(dict(status="PASS", checkpoint_count=24,
        measurement_cells=144, raw_rows=len(raw), paired_summary_rows=len(pairs),
        geometry="raw_euclidean", evaluation_radii=RADII, inner_maximum="estimated",
        starts=2, ascent_steps=10, perturbation_seed=17, adaptation_seeds=ADAPT,
        frozen_bank_seeds=BANK_SEEDS, inventory_sha256=audit["inventory_sha256"],
        input_result_sha256=source_hashes,
        interpretation="Predictor loss sensitivity on fixed nominal and same-shift banks; not a guarantee of global flatness or control superiority."),
        indent=2) + "\n")
    print(f"PASS: 24 checkpoints, 144 cells, {len(raw)} rows; {destination}", flush=True)


if __name__ == "__main__":
    main()

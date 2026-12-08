"""Plot existing fixed-bank sharpness and same-shift latent prediction CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
FAMILIES = ("bthigh_damping", "torso_mass")
SEEDS = (42000001, 42000002, 42000003)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paired(rows: list[dict], *, value: str, key_fields: tuple[str, ...],
           group_fields: tuple[str, ...]) -> list[dict]:
    by_key = {}
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        if key in by_key:
            raise ValueError(f"Duplicate measurement: {key}")
        by_key[key] = row
    records = []
    for row in rows:
        if row["method"] not in ("D-Adam", "DQ-Adam"):
            continue
        other = dict(row)
        other["method"] = row["method"].replace("Adam", "SAM")
        match = by_key.get(tuple(other[field] for field in key_fields))
        if match is None or row["bank_sha256"] != match["bank_sha256"]:
            raise ValueError("Unmatched method or bank in paired comparison")
        records.append({
            **{field: row[field] for field in group_fields},
            "arm": row["method"].split("-")[0],
            "adaptation_seed": int(row["adaptation_seed"]),
            "bank_seed": int(row["bank_seed"] if "bank_seed" in row else row["evaluation_seed"]),
            "adam": float(row[value]),
            "sam": float(match[value]),
        })
    return records


def seed_summary(records: list[dict], group_fields: tuple[str, ...]) -> list[dict]:
    groups = defaultdict(list)
    for row in records:
        key = tuple(row[field] for field in group_fields) + (row["arm"], row["adaptation_seed"])
        groups[key].append(row)
    output = []
    for key, values in sorted(groups.items()):
        if len(values) not in (3, 5) or len({v["bank_seed"] for v in values}) != len(values):
            raise ValueError(f"Incomplete or duplicated bank seeds: {key}")
        adam = float(np.mean([v["adam"] for v in values]))
        sam = float(np.mean([v["sam"] for v in values]))
        output.append({**dict(zip(group_fields + ("arm", "adaptation_seed"), key)),
                       "bank_count": len(values), "adam": adam, "sam": sam,
                       "sam_minus_adam": sam - adam,
                       "relative_percent": 100 * (sam / adam - 1)})
    return output


def draw_sharpness(rows: list[dict], output: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for i, family in enumerate(FAMILIES):
        for j, severity in enumerate((1.0, 1.5)):
            ax = axes[i, j]
            for x, arm in enumerate(("D", "DQ")):
                vals = [r["sam_minus_adam"] * 1e6 for r in rows
                        if r["training_parameter"] == family and
                        float(r["evaluation_severity"]) == severity and r["arm"] == arm]
                if len(vals) != 3:
                    raise ValueError("Expected three adaptation seeds per sharpness panel")
                ax.scatter(np.array([x - .09, x, x + .09]), vals, color="#2271b2",
                           s=32, alpha=.8, zorder=3)
                ax.scatter([x], [np.mean(vals)], color="#bd3e31", marker="D",
                           s=54, zorder=4)
            ax.axhline(0, color=".45", linewidth=.8)
            ax.set_xticks((0, 1), ("D", "DQ"))
            ax.set_xlim(-.4, 1.4)
            ax.set_title(f"{family.replace('_', ' ')} | bank x{severity:g}")
            ax.set_ylabel("SAM − Adam: loss increase (×10⁻⁶)")
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Parameter-space prediction sensitivity | radius 0.01\n"
                 "Blue: adaptation seed; red diamond: seed mean; lower favors SAM")
    fig.savefig(output / "parameter_sharpness_paired.png", dpi=220)
    fig.savefig(output / "parameter_sharpness_paired.pdf")
    plt.close(fig)


def draw_prediction(rows: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for i, family in enumerate(FAMILIES):
        for j, horizon in enumerate((1, 3)):
            ax = axes[i, j]
            for x, arm in enumerate(("D", "DQ")):
                vals = [r["relative_percent"] for r in rows
                        if r["parameter"] == family and
                        int(r["horizon"]) == horizon and r["arm"] == arm]
                if len(vals) != 3:
                    raise ValueError("Expected three adaptation seeds per prediction panel")
                ax.scatter(np.array([x - .09, x, x + .09]), vals, color="#2271b2",
                           s=32, alpha=.8, zorder=3)
                ax.scatter([x], [np.mean(vals)], color="#bd3e31", marker="D",
                           s=54, zorder=4)
            ax.axhline(0, color=".45", linewidth=.8)
            ax.set_xticks((0, 1), ("D", "DQ"))
            ax.set_xlim(-.4, 1.4)
            ax.set_title(f"{family.replace('_', ' ')} | H{horizon}")
            ax.set_ylabel("SAM − Adam: latent MSE (%)")
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Same-shift prediction | trained x1.5, evaluated x1.5\n"
                 "Blue: adaptation seed; red diamond: seed mean; lower favors SAM")
    fig.savefig(output / "same_shift_prediction_paired.png", dpi=220)
    fig.savefig(output / "same_shift_prediction_paired.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-root", type=Path, required=True)
    parser.add_argument("--heldout-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    sharp_path = args.cross_root / "analysis/sharpness/raw_checkpoint_sharpness.csv"
    prediction_path = args.heldout_root / "analysis/prediction_h1_h3.csv"
    inventory_path = args.cross_root / "checkpoint_inventory.csv"
    inventory = read_csv(inventory_path)
    if len(inventory) != 24:
        raise ValueError("Expected 24 final checkpoints")
    inventory_by_key = {(r["method"], r["training_parameter"], int(r["adaptation_seed"])): r
                        for r in inventory}
    if len(inventory_by_key) != 24:
        raise ValueError("Duplicate checkpoint inventory key")
    for (method, family, seed), record in inventory_by_key.items():
        completion = args.heldout_root / "prediction" / method / f"{family}-k1.5-seed{seed}" / "completion.json"
        if json.loads(completion.read_text())["snapshot_sha256"] != record["snapshot_sha256"]:
            raise ValueError(f"Snapshot provenance differs: {completion}")

    sharp = [r for r in read_csv(sharp_path) if float(r["evaluation_radius"]) == .01]
    for row in sharp:
        key = (row["method"], row["training_parameter"], int(row["adaptation_seed"]))
        if row["checkpoint_sha256"] != inventory_by_key[key]["snapshot_sha256"]:
            raise ValueError("Sharpness checkpoint provenance differs")
    sharp_pairs = paired(sharp, value="finite_radius_loss_increase",
                         key_fields=("method", "training_parameter", "evaluation_severity",
                                     "adaptation_seed", "bank_seed", "evaluation_radius"),
                         group_fields=("training_parameter", "evaluation_severity"))
    sharp_summary = seed_summary(sharp_pairs, ("training_parameter", "evaluation_severity"))

    prediction = [r for r in read_csv(prediction_path) if float(r["severity"]) == 1.5
                  and r["method"] in METHODS]
    prediction_pairs = paired(prediction, value="latent_mse",
                              key_fields=("method", "parameter", "severity", "adaptation_seed",
                                          "evaluation_seed", "horizon"),
                              group_fields=("parameter", "horizon"))
    prediction_summary = seed_summary(prediction_pairs, ("parameter", "horizon"))
    if len(sharp_summary) != 24 or len(prediction_summary) != 24:
        raise ValueError("Incomplete adaptation-seed grid")

    args.output.mkdir(parents=True)
    for name, rows in (("sharpness_by_adaptation_seed.csv", sharp_summary),
                       ("prediction_by_adaptation_seed.csv", prediction_summary)):
        with (args.output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    draw_sharpness(sharp_summary, args.output)
    draw_prediction(prediction_summary, args.output)
    manifest = {
        "status": "PASS", "source_sha256": {str(p): sha256(p) for p in
            (sharp_path, prediction_path, inventory_path)},
        "snapshot_hash_matches": 24, "adaptation_seeds": list(SEEDS),
        "sharpness_bank_seeds": 3, "prediction_bank_seeds": 5,
        "scope": "Existing CSVs only: A at bank x1.0/x1.5 and radius 0.01; B at x1.5 only",
        "interpretation": "Exploratory paired adaptation-seed plots; no new model evaluation",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PASS {args.output}")


if __name__ == "__main__":
    main()

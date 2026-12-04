#!/usr/bin/env python3
"""Aggregate completed cross-physics episodes with paired hierarchical intervals."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "tdmpc2"))
from tdmpc2.research.dynamics_shift.cross_dynamics import paired_cluster_interval

METHODS = ("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
ADAPT = (42000001, 42000002, 42000003)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/nsgym"))
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    args = parser.parse_args()
    count = 3 if args.phase == "pilot" else 20
    adapt_seeds = ADAPT[:1] if args.phase == "pilot" else ADAPT
    severities = (1.25, 1.5, 2.) if args.phase == "pilot" else (1., 1.25, 1.5, 2.)
    parameters = ("bthigh_damping",) if args.phase == "pilot" else ("bthigh_damping", "torso_mass")
    root = args.output_root / "cross_dynamics" / args.phase
    output = args.output_root / "analysis" / args.phase
    if output.exists():
        parser.error("Analysis output exists")
    root_manifest_path = args.output_root / "manifest.json"
    root_manifest = json.loads(root_manifest_path.read_text())
    if root_manifest["gate_A"] != "PASS" or root_manifest.get("gate_D") != "PASS":
        raise ValueError("Input audit and complete pilot are required for analysis")
    indexed = {}
    for manifest_path in root.rglob("manifest.json"):
        manifest = json.loads(manifest_path.read_text())
        if manifest["status"] != "PASS" or not manifest["state_unchanged"]:
            raise ValueError(f"Incomplete or mutable evaluation: {manifest_path}")
        for row in read_csv(manifest_path.parent / "episodes.csv"):
            key = (row["training_parameter"], float(row["evaluation_severity"]), row["method"],
                   int(row["adaptation_seed"]), int(row["evaluation_seed"]))
            if key in indexed:
                raise ValueError(f"Duplicate episode {key}")
            indexed[key] = row
    expected = {(p, k, method, adapt, seed) for p in parameters for k in severities
                for method in METHODS for adapt in adapt_seeds
                for seed in range(43000001, 43000001 + count)}
    if set(indexed) != expected:
        raise ValueError(f"Evaluation matrix incomplete: missing {len(expected-set(indexed))}, extra {len(set(indexed)-expected)}")
    frozen_path = args.results / "physical-severity-750k-v1/frozen/episodes.csv"
    frozen = {(r["parameter"], float(r["severity"]), int(r["seed"])): float(r["episode_return"])
              for r in read_csv(frozen_path)}
    rows = []
    for key in sorted(indexed):
        source = indexed[key]
        parameter, severity, method, adapt, seed = key
        baseline = frozen[parameter, severity, seed]
        rows.append(dict(training_parameter=parameter, training_severity=1.5,
            evaluation_severity=severity, method=method, adaptation_seed=adapt,
            evaluation_seed=seed, episode_return=float(source["episode_return"]),
            frozen_return=baseline, frozen_relative_gain=float(source["episode_return"])-baseline,
            discounted_return=float(source["discounted_return"]),
            mean_velocity=float(source["mean_velocity"]), control_cost=float(source["control_cost"]),
            episode_length=int(source["episode_length"]), action_saturation=float(source["action_saturation"]),
            q_bias=float(source["q_bias"]), q_mae=float(source["q_mae"]), q_rmse=float(source["q_rmse"]),
            checkpoint_kind="same_shift" if severity == 1.5 else "unseen_physics"))
    groups = defaultdict(list)
    for row in rows:
        groups[row["training_parameter"], row["evaluation_severity"], row["method"]].append(row)
    summaries = []
    for (parameter, severity, method), group in sorted(groups.items()):
        values = np.array([[next(r["episode_return"] for r in group if
                           r["adaptation_seed"] == adapt and r["evaluation_seed"] == seed)
                           for seed in range(43000001, 43000001 + count)] for adapt in adapt_seeds])
        qmae = [r["q_mae"] for r in group]
        summaries.append(dict(training_parameter=parameter, evaluation_severity=severity,
            method=method, mean_return=float(values.mean()),
            adaptation_seed_sd=float(values.mean(axis=1).std(ddof=1)) if len(adapt_seeds) > 1 else None,
            evaluation_seed_sd_mean=float(values.std(axis=1, ddof=1).mean()),
            mean_q_mae=float(np.mean(qmae)), adaptation_seeds=len(adapt_seeds),
            evaluation_seeds=count, exploratory=args.phase == "pilot"))
    pairs = []
    for parameter in parameters:
        for severity in severities:
            for sam, adam in (("D-SAM", "D-Adam"), ("DQ-SAM", "DQ-Adam")):
                def matrix(method):
                    return np.array([[float(indexed[parameter, severity, method, adapt, seed]["episode_return"])
                        for seed in range(43000001, 43000001 + count)] for adapt in adapt_seeds])
                difference = matrix(sam) - matrix(adam)
                interval = paired_cluster_interval(matrix(sam), matrix(adam)) if args.phase == "full" else None
                pairs.append(dict(training_parameter=parameter, evaluation_severity=severity,
                    sam=sam, adam=adam, mean_difference=float(difference.mean()),
                    ci95_low=interval["ci95_low"] if interval else None,
                    ci95_high=interval["ci95_high"] if interval else None,
                    adaptation_seed_differences=json.dumps(difference.mean(axis=1).tolist()),
                    adaptation_seeds=len(adapt_seeds), evaluation_seeds=count,
                    interval_status="nested_paired_bootstrap" if interval else "NOT_RUN_one_adaptation_seed"))
    output.mkdir(parents=True)
    write_csv(output / "raw_episode_returns.csv", rows)
    write_csv(output / "condition_method_summary.csv", summaries)
    write_csv(output / "paired_sam_adam.csv", pairs)
    if args.phase == "full":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figures = args.output_root / "figures"
        figures.mkdir(exist_ok=True)
        for filename in ("cross_dynamics_return_matrix.png", "sam_minus_adam_cross_dynamics.png"):
            if (figures / filename).exists():
                raise FileExistsError(figures / filename)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for axis, parameter in zip(axes, ("bthigh_damping", "torso_mass")):
            for method in METHODS:
                chosen = sorted((r for r in summaries if r["training_parameter"] == parameter and r["method"] == method),
                                key=lambda r: r["evaluation_severity"])
                axis.errorbar([r["evaluation_severity"] for r in chosen], [r["mean_return"] for r in chosen],
                              yerr=[r["adaptation_seed_sd"] for r in chosen], marker="o", label=method)
            axis.axvline(1.5, color="gray", linestyle=":")
            axis.set(title=parameter, xlabel="Evaluation physics multiplier")
        axes[0].set_ylabel("Episode return; error bar: adaptation-seed SD")
        axes[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(figures / "cross_dynamics_return_matrix.png", dpi=180); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for axis, parameter in zip(axes, ("bthigh_damping", "torso_mass")):
            for sam in ("D-SAM", "DQ-SAM"):
                chosen = sorted((r for r in pairs if r["training_parameter"] == parameter and r["sam"] == sam),
                                key=lambda r: r["evaluation_severity"])
                x = [r["evaluation_severity"] for r in chosen]
                y = [r["mean_difference"] for r in chosen]
                axis.plot(x, y, marker="o", label=sam)
                axis.fill_between(x, [r["ci95_low"] for r in chosen],
                                  [r["ci95_high"] for r in chosen], alpha=.15)
            axis.axhline(0, color="black", linewidth=.8)
            axis.axvline(1.5, color="gray", linestyle=":")
            axis.set(title=parameter, xlabel="Evaluation physics multiplier")
        axes[0].set_ylabel("Paired SAM minus Adam return; nested 95% CI")
        axes[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(figures / "sam_minus_adam_cross_dynamics.png", dpi=180); plt.close(fig)
    (output / "manifest.json").write_text(json.dumps(dict(status="PASS", phase=args.phase,
        adaptive_episodes=len(rows), condition_method_rows=len(summaries), paired_rows=len(pairs),
        frozen_source=str(frozen_path), hierarchy=["training_shift", "adaptation_seed", "evaluation_seed"],
        nominal_duplicate="Both family x1.0 rows are descriptive, not independent shifts",
        interval="resample adaptation clusters then paired evaluation seeds" if args.phase == "full" else "NOT_RUN"), indent=2) + "\n")
    if args.phase == "full":
        root_manifest["gate_E"] = "PASS"
        root_manifest["cross_return_analysis"] = "PASS"
        root_manifest_path.write_text(json.dumps(root_manifest, indent=2) + "\n")
    print("PASS", output, flush=True)


if __name__ == "__main__":
    main()

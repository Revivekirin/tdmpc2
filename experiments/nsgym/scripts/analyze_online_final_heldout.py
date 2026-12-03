#!/usr/bin/env python3
"""Validate and summarize final online held-out returns with nested paired bootstrap."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

METHODS = ("Frozen", "D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
ALL_SEEDS = tuple(range(43000001, 43000021))
ADAPT = (42000001, 42000002, 42000003)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def completed(path):
    if json.loads((path / "completion.json").read_text())["status"] != "PASS":
        raise ValueError(f"Incomplete evaluation: {path}")


def write_csv(path, records):
    if not records:
        raise ValueError(f"Empty table: {path}")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, records[0])
        writer.writeheader()
        writer.writerows(records)


def ret(row, key):
    return float(row[key])


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/nsgym"))
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--evaluation-seed-count", type=int, default=20)
    args = parser.parse_args()
    if args.bootstrap < 1000:
        parser.error("At least 1000 bootstrap replicates required")
    if args.evaluation_seed_count not in (5, 20):
        parser.error("This report supports the five-seed exploratory or 20-seed full protocol")
    seeds = ALL_SEEDS[:args.evaluation_seed_count]
    reduced = args.evaluation_seed_count == 5
    root = args.evaluation
    marker = "final_heldout_5seed_protocol.txt" if reduced else "final_heldout_protocol.txt"
    if not (root / marker).is_file():
        raise ValueError("Not a final held-out evaluation directory")
    output = root / "analysis"
    if output.exists():
        raise ValueError("Analysis already exists; historical output is immutable")
    frozen = args.results / "physical-severity-750k-v1/frozen"
    completed(frozen)
    historical_d = args.results / "dynamics-only-750k-v1/final-snapshot-v2/shifted"
    historical_dq = args.results / "dynamics-q-750k-v1/shifted"
    completed(historical_d)
    completed(historical_dq)
    data = {}
    raw = []

    def add(method, parameter, severity, adapt, evaluation, kind, value, source):
        key = (parameter, severity, method, adapt, evaluation, kind)
        if key in data:
            raise ValueError(f"Duplicate episode: {key}")
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite return: {key}")
        data[key] = value
        raw.append(dict(parameter=parameter, severity=severity, method=method,
                        adaptation_seed=adapt, evaluation_seed=evaluation, kind=kind,
                        episode_return=value, source=str(source)))

    for row in read_csv(frozen / "episodes.csv"):
        if int(row["seed"]) not in seeds:
            continue
        add("Frozen", row["parameter"], float(row["severity"]), 0, int(row["seed"]),
            "shifted", ret(row, "episode_return"), frozen / "episodes.csv")
    conditions = sorted({(x["parameter"], x["severity"]) for x in raw})
    if (len(conditions) != 12 or
            {s for p, s in conditions if p == "bthigh_damping"} != {0.5, 0.75, 1.0, 1.25, 1.5, 2.0} or
            {s for p, s in conditions if p == "torso_mass"} != {0.5, 0.75, 1.0, 1.25, 1.5, 2.0} or
            len(raw) != 12 * len(seeds)):
        raise ValueError("Frozen condition or evaluation-seed coverage differs")
    for parameter, severity in conditions:
        nominal = {int(r["seed"]): ret(r, "episode_return") for r in read_csv(frozen / "episodes.csv")
                   if r["parameter"] == parameter and float(r["severity"]) == 1.0}
        for seed in seeds:
            add("Frozen", parameter, severity, 0, seed, "nominal", nominal[seed], frozen / "episodes.csv")
        s = f"{severity:g}"
        outer = f"{severity:.1f}" if severity in (1.0, 2.0) else s
        for adapt in ADAPT:
            stem = f"{parameter}-k{outer}-seed{adapt}"
            legacy_d = f"{parameter}-k{s}-decision-seed{adapt}"
            legacy_q = f"{parameter}-k{s}-dynamics-q-seed{adapt}"
            sources = [
                ("D-Adam", "shifted", historical_d / legacy_d, "shifted.csv", "decision_return"),
                ("DQ-Adam", "shifted", historical_dq / legacy_q, "shifted.csv", "episode_return"),
            ]
            if reduced:
                sources += [(method, kind, root / "control" / method.lower() / kind / stem,
                             "heldout_results.csv", "episode_return")
                            for method, kinds in (("D-SAM", ("shifted", "nominal")),
                                                  ("D-Adam", ("nominal",)),
                                                  ("DQ-SAM", ("shifted", "nominal")),
                                                  ("DQ-Adam", ("nominal",)))
                            for kind in kinds]
            else:
                sources += [
                    ("D-SAM", "shifted", root / "d-sam" / stem, "heldout_episodes.csv", "episode_return"),
                    ("D-SAM", "nominal", root / "d-sam" / stem, "heldout_episodes.csv", "episode_return"),
                    ("D-Adam", "nominal", root / "d-adam-nominal" / stem, "heldout_episodes.csv", "episode_return"),
                    ("DQ-SAM", "shifted", root / "dq-sam/shifted" / stem, "heldout_results.csv", "episode_return"),
                    ("DQ-SAM", "nominal", root / "dq-sam/nominal" / stem, "heldout_results.csv", "episode_return"),
                    ("DQ-Adam", "nominal", root / "dq-adam-nominal" / stem, "heldout_results.csv", "episode_return"),
                ]
            for method, kind, directory, filename, value_key in sources:
                completed(directory)
                path = directory / filename
                rows = read_csv(path)
                if not reduced and directory in (root / "d-sam" / stem, root / "d-adam-nominal" / stem):
                    rows = [r for r in rows if r["kind"] == kind]
                rows = [r for r in rows if int(r.get("evaluation_seed", r.get("seed"))) in seeds]
                if len(rows) != len(seeds):
                    raise ValueError(f"Expected {len(seeds)} episodes: {path}, {kind}")
                for row in rows:
                    seed = int(row.get("evaluation_seed", row.get("seed")))
                    add(method, parameter, severity, adapt, seed, kind, ret(row, value_key), path)
    expected = len(conditions) * len(seeds) * (2 + 4 * 3 * 2)
    if len(data) != expected:
        raise ValueError(f"Episode coverage differs: {len(data)} vs {expected}")

    rng = np.random.default_rng(20261203)
    method_rows, paired_rows, nominal_rows = [], [], []
    for parameter, severity in conditions:
        for kind in ("shifted", "nominal"):
            frozen_vector = np.array([data[parameter, severity, "Frozen", 0, seed, kind] for seed in seeds])
            for method in METHODS:
                matrix = (frozen_vector[None, :] if method == "Frozen" else
                          np.array([[data[parameter, severity, method, adapt, seed, kind]
                                     for seed in seeds] for adapt in ADAPT]))
                adaptation_means = matrix.mean(axis=1)
                if method == "Frozen":
                    draws = frozen_vector[rng.integers(0, len(seeds), (args.bootstrap, len(seeds)))].mean(axis=1)
                else:
                    clusters = rng.integers(0, 3, (args.bootstrap, 3, 1))
                    episodes = rng.integers(0, len(seeds), (args.bootstrap, 3, len(seeds)))
                    draws = matrix[clusters, episodes].mean(axis=(1, 2))
                mean_lo, mean_hi = np.quantile(draws, [0.025, 0.975])
                method_rows.append(dict(parameter=parameter, severity=severity, kind=kind, method=method,
                                        mean_return=float(matrix.mean()),
                                        ci95_low=float(mean_lo), ci95_high=float(mean_hi),
                                        adaptation_seed_sd=float(adaptation_means.std(ddof=1)) if method != "Frozen" else "",
                                        evaluation_seed_sd=float(matrix.std(ddof=1)),
                                        frozen_relative_gain=float(matrix.mean() - frozen_vector.mean()),
                                        adaptation_seed_means=json.dumps(adaptation_means.tolist())))
                if kind == "nominal":
                    if method == "Frozen":
                        retention_ci = (1.0, 1.0)
                    else:
                        baseline_draws = frozen_vector[episodes].mean(axis=(1, 2))
                        retention_ci = np.quantile(draws / baseline_draws, [0.025, 0.975])
                    nominal_rows.append(dict(parameter=parameter, severity=severity, method=method,
                                             mean_return=float(matrix.mean()), frozen_nominal=float(frozen_vector.mean()),
                                             retention_ratio=float(matrix.mean() / frozen_vector.mean()),
                                             retention_ci95_low=float(retention_ci[0]),
                                             retention_ci95_high=float(retention_ci[1]),
                                             degradation=float(matrix.mean() - frozen_vector.mean())))
            if kind == "shifted":
                for sam, adam in (("D-SAM", "D-Adam"), ("DQ-SAM", "DQ-Adam")):
                    diff = np.array([[data[parameter, severity, sam, adapt, seed, kind] -
                                      data[parameter, severity, adam, adapt, seed, kind]
                                      for seed in seeds] for adapt in ADAPT])
                    # Resample adaptation clusters and paired evaluation seeds within each selected cluster.
                    clusters = rng.integers(0, 3, (args.bootstrap, 3, 1))
                    episodes = rng.integers(0, len(seeds), (args.bootstrap, 3, len(seeds)))
                    draws = diff[clusters, episodes].mean(axis=(1, 2))
                    lo, hi = np.quantile(draws, [0.025, 0.975])
                    paired_rows.append(dict(parameter=parameter, severity=severity, sam=sam, adam=adam,
                                            mean_difference=float(diff.mean()), ci95_low=float(lo), ci95_high=float(hi),
                                            adaptation_seed_differences=json.dumps(diff.mean(axis=1).tolist()),
                                            bootstrap_replicates=args.bootstrap))
    prediction_rows = []
    prediction_sources = set()
    for parameter, severity in conditions:
        outer = f"{severity:.1f}" if severity in (1.0, 2.0) else f"{severity:g}"
        for method in METHODS:
            adapts = (0,) if method == "Frozen" else ADAPT
            for adapt in adapts:
                stem = f"{parameter}-k{outer}" + (f"-seed{adapt}" if adapt else "")
                directory = root / "prediction" / method / stem
                completed(directory)
                source = directory / "prediction.csv"
                rows = read_csv(source)
                if len(rows) != 2 * len(seeds) or {(int(r["evaluation_seed"]), int(r["horizon"])) for r in rows} != {(s, h) for s in seeds for h in (1, 3)}:
                    raise ValueError(f"Prediction coverage differs: {directory}")
                prediction_rows.extend(rows)
                prediction_sources.add(source)
    groups = defaultdict(list)
    for row in prediction_rows:
        groups[(row["parameter"], float(row["severity"]), row["method"], int(row["horizon"]))].append(float(row["latent_mse"]))
    prediction_summary = [dict(parameter=p, severity=s, method=m, horizon=h,
                               mean_latent_mse=float(np.mean(values)),
                               episode_sd=float(np.std(values, ddof=1)), episodes=len(values))
                          for (p, s, m, h), values in sorted(groups.items())]
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("raw_episode_returns.csv", raw), ("condition_methods.csv", method_rows),
                       ("paired_sam_minus_adam.csv", paired_rows), ("nominal_retention.csv", nominal_rows),
                       ("prediction_h1_h3.csv", prediction_rows),
                       ("prediction_h1_h3_summary.csv", prediction_summary)):
        write_csv(output / name, rows)
    input_files = {Path(r["source"]) for r in raw}
    input_files.update(prediction_sources)
    input_hashes = {str(path): sha256(path) for path in sorted(input_files)}
    (output / "input_hashes.json").write_text(json.dumps(input_hashes, indent=2) + "\n")
    checkpoint = args.results / "nominal-server4-20261108-nohup-01/checkpoint-000750000"
    (output / "manifest.json").write_text(json.dumps(dict(status="PASS", conditions=len(conditions),
        raw_episodes=len(raw), prediction_rows=len(prediction_rows), bootstrap=args.bootstrap,
        evaluation_seeds=seeds, full_20_seed_protocol=not reduced,
        nominal_model_sha256=sha256(checkpoint / "model.pt"),
        nominal_optimizer_sha256=sha256(checkpoint / "optimizers.pt"),
        frozen_bank_index_sha256=sha256(frozen / "dataset_index.json"),
        input_hashes_file="input_hashes.json",
        hierarchy=["physical_condition", "adaptation_seed", "evaluation_seed"],
        interpretation="Bootstrap intervals are exploratory with only three adaptation seeds."), indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{p}\n×{s:g}" for p, s in conditions]
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
    for ax, parameter in zip(axes, ("bthigh_damping", "torso_mass")):
        indices = [i for i, (p, _) in enumerate(conditions) if p == parameter]
        for method in METHODS:
            values = [next(float(r["mean_return"]) for r in method_rows if
                           r["parameter"] == conditions[i][0] and r["severity"] == conditions[i][1] and
                           r["kind"] == "shifted" and r["method"] == method) for i in indices]
            ax.plot(indices, values, marker="o", label=method)
        ax.set_ylabel("Shifted return")
        ax.set_title(parameter)
        ax.grid(alpha=.2)
    axes[-1].set_xticks(range(len(conditions)), labels)
    axes[0].legend(ncol=5)
    fig.tight_layout()
    fig.savefig(output / "shifted_return_by_condition.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(15, 5))
    for j, sam in enumerate(("D-SAM", "DQ-SAM")):
        rows = [next(r for r in paired_rows if r["parameter"] == p and r["severity"] == s and r["sam"] == sam)
                for p, s in conditions]
        x = np.arange(len(conditions)) + (j - .5) * .18
        y = np.array([float(r["mean_difference"]) for r in rows])
        lo = np.array([float(r["ci95_low"]) for r in rows])
        hi = np.array([float(r["ci95_high"]) for r in rows])
        ax.vlines(x, lo, hi, alpha=.7)
        ax.scatter(x, y, label=f"{sam} minus Adam")
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(conditions)), labels)
    ax.set_ylabel("Paired return difference; nested bootstrap 95% interval")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "sam_minus_adam_by_condition.png", dpi=160)
    plt.close(fig)
    print(f"PASS: {len(raw)} returns, {len(prediction_rows)} prediction rows, {len(conditions)} conditions")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Disposable, read-only nominal/shifted predictor-loss trajectory experiment.

All implementation lives in tests/.  `audit` needs only the standard library;
`run` needs the original CUDA TD-MPC2 environment.  Missing checkpoints stay
missing: the command never substitutes a nearby transition or another run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
RESULTS = ROOT / "results/nsgym"
DEFAULT_OUTPUT = RESULTS / "exploratory_shared_loss_test_v1"
NOMINAL = RESULTS / "nominal-server4-20261108-nohup-01/checkpoint-000750000"
BANKS = RESULTS / "physical-severity-750k-v1/frozen"
FAMILIES = ("bthigh_damping", "torso_mass")
METHODS = ("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
SEEDS = (42000001, 42000002, 42000003)
EVAL_SEEDS = tuple(range(43000001, 43000021))
MILESTONES = (0, 300, 750, 1500, 2250, 3000)
HORIZONS = ("h1", "h3")
NOMINAL_FACTOR = 1.25
SHIFTED_FACTOR = 0.50


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_dir(family: str, method: str, seed: int) -> Path:
    if method == "D-Adam":
        return (RESULTS / "dynamics-only-750k-v1/runs/fixed-decision" /
                f"{family}-k1.5-decision-seed{seed}")
    if method == "DQ-Adam":
        return (RESULTS / "dynamics-q-750k-v1/runs/fixed-decision" /
                f"{family}-k1.5-dynamics-q-seed{seed}")
    scope = "decision" if method == "D-SAM" else "dynamics-q"
    branch = "d-sam" if method == "D-SAM" else "dq-sam"
    return (RESULTS / "online-sam-grid12-v1" / branch /
            f"{family}-k1.5-seed{seed}" / f"{family}-k1.5-{scope}-seed{seed}")


def inventory() -> tuple[list[dict], list[dict], dict]:
    """Validate identity, complete bank grid, and every existing snapshot hash."""
    metadata = json.loads((NOMINAL / "metadata.json").read_text())
    nominal_hash = sha256(NOMINAL / "model.pt")
    if (metadata["model_sha256"] != nominal_hash or
            metadata["optimizer_sha256"] != sha256(NOMINAL / "optimizers.pt")):
        raise ValueError("Nominal checkpoint hash differs from metadata")
    bank_manifest = json.loads((BANKS / "manifest.json").read_text())
    bank_completion = json.loads((BANKS / "completion.json").read_text())
    if (bank_manifest["expected_checkpoint_sha256"] != nominal_hash or
            bank_completion["status"] != "PASS"):
        raise ValueError("Frozen-bank checkpoint provenance differs")
    selected = {}
    for row in json.loads((BANKS / "dataset_index.json").read_text()):
        condition = row["condition"]
        family, severity, seed = (condition.get("parameter"),
                                  float(condition.get("severity", -1)), int(row["seed"]))
        if (family not in FAMILIES or severity not in (1.0, 1.5) or
                seed not in EVAL_SEEDS):
            continue
        if (condition.get("schedule") != "fixed" or
                row.get("source") != "closed_loop_frozen"):
            raise ValueError("Evaluation bank is not fixed frozen-policy data")
        key = family, severity, seed
        if key in selected:
            raise ValueError(f"Duplicate bank {key}")
        path = BANKS / row["file"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Bank hash differs: {path}")
        selected[key] = row
    required = {(family, severity, seed) for family in FAMILIES
                for severity in (1.0, 1.5) for seed in EVAL_SEEDS}
    if set(selected) != required:
        raise ValueError(f"Missing evaluation banks: {sorted(required - set(selected))}")
    runs, missing = [], []
    for family in FAMILIES:
        for method in METHODS:
            for seed in SEEDS:
                directory = snapshot_dir(family, method, seed)
                manifest_path, completion_path = directory / "manifest.json", directory / "completion.json"
                manifest = json.loads(manifest_path.read_text())
                completion = json.loads(completion_path.read_text())
                ident = manifest["identity"]
                if (completion.get("status") != "PASS" or
                        ident["parameter"] != family or
                        float(ident["severity"]) != 1.5 or
                        int(ident["adaptation_seed"]) != seed or
                        ident["schedule"] != "fixed" or
                        manifest.get("checkpoint_sha256") != nominal_hash):
                    raise ValueError(f"Run provenance differs: {directory}")
                for milestone in MILESTONES:
                    path = directory / f"snapshot-{milestone:07d}.pt"
                    identity = dict(family=family, method=method, adaptation_seed=seed,
                                    milestone=milestone)
                    if not path.is_file():
                        missing.append(identity)
                        continue
                    runs.append({**identity, "path": str(path), "sha256": sha256(path),
                                 "run_manifest": str(manifest_path),
                                 "run_manifest_sha256": sha256(manifest_path)})
    if len(runs) + len(missing) != 2 * 4 * 3 * 6:
        raise AssertionError("Inventory cardinality differs")
    info = dict(status="PARTIAL" if missing else "PASS", nominal_model_sha256=nominal_hash,
                nominal_optimizer_sha256=metadata["optimizer_sha256"],
                bank_index_sha256=sha256(BANKS / "dataset_index.json"),
                source_sha256=sha256(Path(__file__)),
                requested_snapshots=144, available_snapshots=len(runs),
                missing_snapshots=missing, no_training=True, no_simulator=True,
                thresholds=dict(nominal="1.25 × Frozen nominal MSE",
                                shifted="0.50 × Frozen shifted MSE",
                                selection="Prespecified from Frozen on the same banks, per family and horizon"),
                nominal_bank="same-family ×1.0", shifted_bank="same-family ×1.5",
                evaluation_seeds=list(EVAL_SEEDS), h3="all valid within-episode 3-action windows")
    return runs, [selected[key] for key in sorted(selected)], info


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows and fields is None:
        raise ValueError("Cannot infer empty CSV schema")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preflight(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"New output directory already exists: {output}")
    runs, banks, info = inventory()
    output.mkdir(parents=True)
    write_csv(output / "checkpoint_inventory.csv", runs)
    write_csv(output / "bank_inventory.csv", [dict(
        family=row["condition"]["parameter"], severity=row["condition"]["severity"],
        evaluation_seed=row["seed"], file=row["file"], sha256=row["sha256"])
        for row in banks])
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    (output / "FINDINGS.md").write_text(
        "# Exploratory shared-loss test\n\n"
        f"Status: **{info['status']}**. Verified {len(runs)}/144 requested snapshots "
        f"and {len(banks)}/80 relevant fixed banks. No losses have been evaluated yet.\n\n"
        "Full four-method milestone comparison needs the missing original Adam snapshots. "
        "Do not relabel other transition counts or substitute the nominal checkpoint.\n")
    print(f"{info['status']} audit: {len(runs)}/144 snapshots, {len(banks)}/80 banks; "
          f"missing={len(info['missing_snapshots'])}", flush=True)


def pareto_flags(points: list[dict]) -> list[bool]:
    """Two-loss Pareto status among evaluated candidate checkpoints only."""
    return [not any((other["nominal_mse"] <= row["nominal_mse"] and
                     other["shifted_mse"] <= row["shifted_mse"] and
                     (other["nominal_mse"] < row["nominal_mse"] or
                      other["shifted_mse"] < row["shifted_mse"]))
                    for j, other in enumerate(points) if j != i)
            for i, row in enumerate(points)]


def analyze(output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = json.loads((output / "manifest.json").read_text())
    with (output / "raw_losses.csv").open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    expected = (2 + info["available_snapshots"]) * 2 * 20 * 2
    if len(raw) != expected:
        raise ValueError(f"Raw coverage {len(raw)} differs from expected {expected}")
    grouped = defaultdict(list)
    for row in raw:
        grouped[(row["family"], row["method"], row["adaptation_seed"],
                 int(row["milestone"]), row["horizon"], row["bank_role"])].append(float(row["mse"]))
    pairs = {}
    for (family, method, seed, milestone, horizon, role), values in grouped.items():
        if len(values) != 20 or not all(math.isfinite(v) for v in values):
            raise ValueError("Incomplete/nonfinite evaluation-seed cohort")
        key = family, method, seed, milestone, horizon
        pairs.setdefault(key, {})[role] = statistics.fmean(values)
    frozen = {(f, h): vals for (f, m, s, t, h), vals in pairs.items() if m == "Frozen"}
    summary = []
    for (family, method, seed, milestone, horizon), values in sorted(pairs.items()):
        if set(values) != {"nominal", "shifted"}:
            raise ValueError("Missing matched nominal/shifted bank")
        base = frozen[family, horizon]
        en = NOMINAL_FACTOR * base["nominal"]
        es = SHIFTED_FACTOR * base["shifted"]
        if min(en, es) <= 0:
            raise ValueError("Frozen-reference threshold must be positive")
        violation = math.hypot(max(values["nominal"] / en - 1, 0),
                               max(values["shifted"] / es - 1, 0))
        summary.append(dict(family=family, method=method, adaptation_seed=seed,
                            milestone=milestone, horizon=horizon,
                            nominal_mse=values["nominal"], shifted_mse=values["shifted"],
                            epsilon_nominal=en, epsilon_shifted=es,
                            acceptable=int(violation == 0), region_distance=violation))
    write_csv(output / "summary.csv", summary)
    pareto = []
    for family in FAMILIES:
        for horizon in HORIZONS:
            subset = [row for row in summary if row["family"] == family and
                      row["horizon"] == horizon]
            for row, flag in zip(subset, pareto_flags(subset)):
                pareto.append({**row, "observed_nondominated": int(flag)})
    write_csv(output / "observed_pareto.csv", pareto)
    figures = output / "figures"
    figures.mkdir(exist_ok=False)
    colors = {"D-Adam": "#1f77b4", "D-SAM": "#ff7f0e",
              "DQ-Adam": "#2ca02c", "DQ-SAM": "#d62728", "Frozen": "black"}
    marks = {42000001: "o", 42000002: "s", 42000003: "^"}
    for family in FAMILIES:
        for horizon in HORIZONS:
            subset = [row for row in summary if row["family"] == family and row["horizon"] == horizon]
            base = next(row for row in subset if row["method"] == "Frozen")
            for kind in ("loss_trajectory", "loss_vs_transitions", "observed_pareto"):
                fig, axes = (plt.subplots(1, 2, figsize=(11, 4.4)) if kind == "loss_vs_transitions"
                             else (plt.figure(figsize=(7, 5.5)), None))
                ax = axes if axes is not None else fig.subplots()
                for method in METHODS:
                    for seed in SEEDS:
                        line = sorted((r for r in subset if r["method"] == method and
                                       int(r["adaptation_seed"]) == seed),
                                      key=lambda r: int(r["milestone"]))
                        if not line:
                            continue
                        label = f"{method} {seed}"
                        if kind == "loss_vs_transitions":
                            x = [int(r["milestone"]) for r in line]
                            for a, field in zip(ax, ("nominal_mse", "shifted_mse")):
                                a.plot(x, [r[field] for r in line], color=colors[method],
                                       marker=marks[seed], alpha=.65, label=label)
                        else:
                            ax.plot([r["nominal_mse"] for r in line],
                                    [r["shifted_mse"] for r in line],
                                    color=colors[method], marker=marks[seed], alpha=.7,
                                    label=label)
                            for r in line:
                                if kind == "loss_trajectory":
                                    ax.annotate(str(r["milestone"]),
                                                (r["nominal_mse"], r["shifted_mse"]), fontsize=6)
                if kind == "loss_vs_transitions":
                    for a, role, limit in zip(ax, ("nominal", "shifted"),
                                              (base["epsilon_nominal"], base["epsilon_shifted"])):
                        a.axhline(limit, color="gray", linestyle="--", label="threshold")
                        a.set(xlabel="Adaptation transitions", ylabel=f"{role} {horizon.upper()} MSE")
                    ax[0].legend(fontsize=6, ncol=2)
                else:
                    from matplotlib.patches import Rectangle
                    ax.add_patch(Rectangle((0, 0), base["epsilon_nominal"],
                                           base["epsilon_shifted"], facecolor="green",
                                           alpha=.12, edgecolor="none"))
                    ax.plot(base["nominal_mse"], base["shifted_mse"], "*", color="black",
                            markersize=12, label="Frozen")
                    if kind == "observed_pareto":
                        selected = [r for r in pareto if r["family"] == family and
                                    r["horizon"] == horizon and r["observed_nondominated"]]
                        ax.scatter([r["nominal_mse"] for r in selected],
                                   [r["shifted_mse"] for r in selected], facecolors="none",
                                   edgecolors="black", s=110, linewidths=1.3,
                                   label="Observed Pareto")
                    ax.set(xlabel=f"Nominal {horizon.upper()} MSE",
                           ylabel=f"Shifted {horizon.upper()} MSE")
                    ax.legend(fontsize=6, ncol=2)
                fig.suptitle(f"{family} ×1.5 | {horizon.upper()} | {kind.replace('_', ' ')}")
                fig.tight_layout()
                stem = f"{family}_{horizon}_{kind}"
                fig.savefig(figures / f"{stem}.png", dpi=180)
                fig.savefig(figures / f"{stem}.pdf")
                plt.close(fig)
    info.update(status="PARTIAL" if info["missing_snapshots"] else "PASS",
                evaluated_rows=len(raw), summary_rows=len(summary),
                observed_acceptable=sum(int(r["acceptable"]) for r in summary),
                figures_png=12, optimizer_steps=0, simulator_steps=0)
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    (output / "FINDINGS.md").write_text(findings(summary, info))
    print(f"{info['status']} analysis: {len(summary)} checkpoint/horizon rows; "
          f"acceptable={info['observed_acceptable']}", flush=True)


def findings(rows: list[dict], info: dict) -> str:
    text = ["# Nominal–shifted prediction-loss trajectories", "",
            f"Status: **{info['status']}**; {info['available_snapshots']}/144 requested snapshots.",
            "", "Thresholds were fixed before inspecting adapted losses: nominal ≤ "
            "1.25 × Frozen nominal MSE and shifted ≤ 0.50 × Frozen shifted MSE, "
            "separately for each family and horizon on identical held-out banks.", ""]
    for family in FAMILIES:
        for horizon in HORIZONS:
            subset = [r for r in rows if r["family"] == family and r["horizon"] == horizon]
            text.append(f"## {family} {horizon.upper()}")
            text.append("")
            for method in METHODS:
                selected = [r for r in subset if r["method"] == method]
                final = [r for r in selected if r["milestone"] == 3000]
                acceptable = [r for r in selected if r["acceptable"]]
                tradeoff_steps = 0
                entered_then_left = 0
                for seed in SEEDS:
                    path = sorted((r for r in selected if str(r["adaptation_seed"]) == str(seed)),
                                  key=lambda r: r["milestone"])
                    tradeoff_steps += sum((b["nominal_mse"] > a["nominal_mse"] and
                                           b["shifted_mse"] < a["shifted_mse"])
                                          for a, b in zip(path, path[1:]))
                    entered_then_left += any(a["acceptable"] and not b["acceptable"]
                                             for a, b in zip(path, path[1:]))
                text.append(f"- {method}: {len(selected)}/18 requested seed/milestone points; "
                            f"acceptable {len(acceptable)}; final mean nominal/shifted "
                            f"{statistics.fmean(r['nominal_mse'] for r in final):.6g} / "
                            f"{statistics.fmean(r['shifted_mse'] for r in final):.6g}; "
                            f"observed nominal-up/shifted-down steps {tradeoff_steps}; "
                            f"seed paths leaving after entry {entered_then_left}/3. "
                            "A missing milestone can conceal an entry or exit.")
            for adam, sam in (("D-Adam", "D-SAM"), ("DQ-Adam", "DQ-SAM")):
                common = sorted({r["milestone"] for r in subset if r["method"] == adam} &
                                {r["milestone"] for r in subset if r["method"] == sam})
                for milestone in common:
                    better = sum(next(r for r in subset if r["method"] == sam and
                                      str(r["adaptation_seed"]) == str(seed) and
                                      r["milestone"] == milestone)["region_distance"] <
                                 next(r for r in subset if r["method"] == adam and
                                      str(r["adaptation_seed"]) == str(seed) and
                                      r["milestone"] == milestone)["region_distance"]
                                 for seed in SEEDS)
                    text.append(f"- {sam} closer than {adam} at matched t={milestone}: "
                                f"{better}/3 adaptation seeds (normalized threshold violation).")
            text.append("")
    text.extend(["Only sampled checkpoints were evaluated. Missing Adam milestones prevent "
                 "a complete trajectory or enter/leave comparison across all methods. "
                 "Prediction overlap cannot establish closed-loop control robustness. "
                 "Cross-condition bank visitation also differs.", ""])
    return "\n".join(text)


def finish(output: Path) -> None:
    """Finish a completed evaluation after a report-only failure; never load a model."""
    info = json.loads((output / "manifest.json").read_text())
    raw = read_csv(output / "raw_losses.csv")
    summary = read_csv(output / "summary.csv")
    pareto = read_csv(output / "observed_pareto.csv")
    expected_raw = (2 + info["available_snapshots"]) * 80
    expected_summary = (2 + info["available_snapshots"]) * 2
    if (len(raw) != expected_raw or len(summary) != expected_summary or
            len(pareto) != expected_summary):
        raise ValueError("Saved evaluation coverage is incomplete")
    checkpoint_hashes = {r["sha256"] for r in read_csv(output / "checkpoint_inventory.csv")}
    checkpoint_hashes.add(info["nominal_model_sha256"])
    bank_hashes = {r["sha256"] for r in read_csv(output / "bank_inventory.csv")}
    grouped = defaultdict(list)
    for row in raw:
        if (row["checkpoint_sha256"] not in checkpoint_hashes or
                row["bank_sha256"] not in bank_hashes or
                not math.isfinite(float(row["mse"]))):
            raise ValueError("Saved raw row has invalid provenance or loss")
        key = (row["family"], row["method"], row["adaptation_seed"],
               int(row["milestone"]), row["horizon"], row["bank_role"])
        grouped[key].append(float(row["mse"]))
    for row in summary:
        base = (row["family"], row["method"], row["adaptation_seed"],
                int(row["milestone"]), row["horizon"])
        for role in ("nominal", "shifted"):
            values = grouped[base + (role,)]
            if (len(values) != 20 or not math.isclose(
                    statistics.fmean(values), float(row[f"{role}_mse"]),
                    rel_tol=1e-10, abs_tol=1e-12)):
                raise ValueError("Saved summary differs from raw bank losses")
        row["milestone"] = int(row["milestone"])
        row["acceptable"] = int(row["acceptable"])
        for field in ("nominal_mse", "shifted_mse", "region_distance"):
            row[field] = float(row[field])
    figures = output / "figures"
    if len(list(figures.glob("*.png"))) != 12 or len(list(figures.glob("*.pdf"))) != 12:
        raise ValueError("Saved figures are incomplete")
    info.update(status="PARTIAL" if info["missing_snapshots"] else "PASS",
                evaluated_rows=len(raw), summary_rows=len(summary),
                observed_acceptable=sum(r["acceptable"] for r in summary),
                figures_png=12, optimizer_steps=0, simulator_steps=0,
                raw_losses_sha256=sha256(output / "raw_losses.csv"),
                report_recovered_without_model_evaluation=True)
    (output / "FINDINGS.md").write_text(findings(summary, info))
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{info['status']} report recovered from {len(raw)} saved raw rows; "
          "no model evaluation", flush=True)


def run(output: Path, batch_size: int) -> None:
    import torch
    from research.dynamics_shift.checkpoint_control_runner import load_agent, _state_digest
    from research.dynamics_shift.cross_prediction_reward import evaluate_bank
    from research.dynamics_shift.evaluation_bank import load_trajectory

    info = json.loads((output / "manifest.json").read_text())
    if info["source_sha256"] != sha256(Path(__file__)):
        raise ValueError("Analysis source changed after preflight")
    runs, banks, fresh = inventory()
    if ([r["sha256"] for r in runs] != [r["sha256"] for r in read_csv(output / "checkpoint_inventory.csv")] or
            fresh["bank_index_sha256"] != info["bank_index_sha256"]):
        raise ValueError("Checkpoint/bank provenance changed after preflight")
    relevant = [r for r in banks if float(r["condition"]["severity"]) in (1.0, 1.5)]
    loaded = {(r["condition"]["parameter"], float(r["condition"]["severity"]), int(r["seed"])):
              load_trajectory(BANKS, r) for r in relevant}
    checkpoints = [dict(family=family, method="Frozen", adaptation_seed="none",
                        milestone=0, path=str(NOMINAL / "model.pt"),
                        sha256=info["nominal_model_sha256"]) for family in FAMILIES] + runs
    measurements = output / "measurements"
    measurements.mkdir(exist_ok=True)
    rows = []
    started = time.perf_counter()
    with torch.no_grad():
        for i, checkpoint in enumerate(checkpoints, 1):
            stem = (f"{checkpoint['family']}-{checkpoint['method']}-"
                    f"{checkpoint['adaptation_seed']}-t{checkpoint['milestone']:07d}")
            result_path = measurements / f"{stem}.csv"
            done_path = measurements / f"{stem}.json"
            if done_path.exists():
                done = json.loads(done_path.read_text())
                if (done.get("status") != "PASS" or
                        done.get("checkpoint_sha256") != checkpoint["sha256"] or
                        not result_path.is_file() or
                        done.get("result_sha256") != sha256(result_path)):
                    raise ValueError(f"Completed checkpoint measurement changed: {stem}")
                prior = read_csv(result_path)
                if len(prior) != 80:
                    raise ValueError(f"Incomplete checkpoint measurement: {stem}")
                rows.extend(prior)
                print(f"SKIP PASS {i}/{len(checkpoints)} {stem}", flush=True)
                continue
            if result_path.exists():
                raise ValueError(f"Unverified orphan measurement: {result_path}")
            agent = load_agent(Path(checkpoint["path"]), NOMINAL)
            agent.model.eval()
            before = _state_digest(agent.model.state_dict())
            family = checkpoint["family"]
            checkpoint_rows = []
            for role, severity in (("nominal", 1.0), ("shifted", 1.5)):
                for seed in EVAL_SEEDS:
                    record = loaded[family, severity, seed]
                    metrics = evaluate_bank(agent.model, agent.cfg, {**record,
                        "rewards": __import__("numpy").zeros(len(record["actions"]), dtype="float32")},
                        batch_size=batch_size)
                    if (metrics["h1_transitions"] != len(record["actions"]) or
                            metrics["h3_windows"] != len(record["actions"]) - 2):
                        raise ValueError("H1/H3 episode window alignment differs")
                    for horizon in HORIZONS:
                        checkpoint_rows.append(dict(family=family, method=checkpoint["method"],
                                         adaptation_seed=checkpoint["adaptation_seed"],
                                         milestone=checkpoint["milestone"], horizon=horizon,
                                         bank_role=role, evaluation_seed=seed,
                                         mse=metrics[f"{horizon}_mse"],
                                         windows=metrics["h1_transitions" if horizon == "h1" else "h3_windows"],
                                         checkpoint_sha256=checkpoint["sha256"],
                                         bank_sha256=record["bank_sha256"]))
            if _state_digest(agent.model.state_dict()) != before:
                raise ValueError("Evaluation changed model state")
            if len(checkpoint_rows) != 80:
                raise ValueError("Incomplete checkpoint bank coverage")
            temporary = result_path.with_suffix(".csv.tmp")
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(checkpoint_rows[0]))
                writer.writeheader()
                writer.writerows(checkpoint_rows)
            os.replace(temporary, result_path)
            done_path.write_text(json.dumps(dict(status="PASS",
                checkpoint_sha256=checkpoint["sha256"],
                result_sha256=sha256(result_path), rows=80), indent=2) + "\n")
            rows.extend(checkpoint_rows)
            print(f"EVAL {i}/{len(checkpoints)} {family} {checkpoint['method']} "
                  f"{checkpoint['adaptation_seed']} t={checkpoint['milestone']}", flush=True)
            del agent
    write_csv(output / "raw_losses.csv", rows)
    info["runtime_seconds"] = time.perf_counter() - started
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    analyze(output)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "run", "analyze", "finish"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()
    if args.phase == "audit":
        preflight(args.output)
    elif args.phase == "run":
        if args.batch_size < 1 or (args.output / "raw_losses.csv").exists():
            raise ValueError("Invalid batch size or raw losses already exist")
        run(args.output, args.batch_size)
    elif args.phase == "analyze":
        analyze(args.output)
    else:
        finish(args.output)


if __name__ == "__main__":
    main()

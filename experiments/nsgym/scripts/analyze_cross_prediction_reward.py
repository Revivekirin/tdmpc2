#!/usr/bin/env python3
"""Combine matched prediction/reward measurements with reused control returns."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("Frozen", "D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
FAMILIES = ("bthigh_damping", "torso_mass")
SEVERITIES = (1.0, 1.25, 1.5, 2.0)
METRICS = ("h1_mse", "h3_mse", "reward_mae", "reward_mse", "reward_bias")
FIELDS = ("method", "training_family", "training_severity", "adaptation_seed",
          "evaluation_family", "evaluation_severity", "evaluation_seed",
          "checkpoint_sha256", "bank_sha256", *METRICS,
          "h1_transitions", "h3_windows", "episode_return", "frozen_return",
          "frozen_relative_gain", "prediction_status", "reward_status", "control_status")


def read(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path: Path, rows: list[dict], fields) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict) -> tuple:
    return (row["method"], row["training_family"], str(row["adaptation_seed"]),
            row["evaluation_family"], float(row["evaluation_severity"]),
            int(row["evaluation_seed"]))


def merge(output: Path) -> tuple[list[dict], int]:
    inventory = read(output / "checkpoint_inventory.csv")
    models = {(r["method"], r["training_parameter"], str(r["adaptation_seed"])): r
              for r in inventory}
    banks = {(r["evaluation_family"], float(r["evaluation_severity"]),
              int(r["seed"])): r for r in read(output / "bank_inventory.csv")}
    controls = {key(row): row for row in read(output / "raw_control_reused.csv")}
    measured = {}
    complete = 0
    for model in inventory:
        name = ("frozen" if model["method"] == "Frozen" else
                f"{model['method'].lower()}-{model['training_parameter']}-seed{model['adaptation_seed']}")
        path = output / "measurements" / f"{name}.csv"
        done = output / "measurements" / f"{name}.json"
        if not path.exists() and not done.exists():
            continue
        if not path.exists() or not done.exists():
            raise ValueError(f"Incomplete measurement files: {name}")
        status = json.loads(done.read_text())
        rows = read(path)
        if (status.get("status") != "PASS" or status["result_sha256"] != digest(path) or
                status["snapshot_sha256"] != model["snapshot_sha256"] or len(rows) != 160):
            raise ValueError(f"Measurement provenance mismatch: {name}")
        complete += 1
        for row in rows:
            expected = banks[(row["evaluation_family"], float(row["evaluation_severity"]),
                              int(row["evaluation_seed"]))]
            if (row["checkpoint_sha256"] != model["snapshot_sha256"] or
                    row["bank_sha256"] != expected["sha256"] or
                    int(row["h1_transitions"]) != int(expected["transitions"]) or
                    int(row["h3_windows"]) != int(expected["h3_windows"])):
                raise ValueError("Measurement/bank identity or count differs")
            row["prediction_status"] = row["reward_status"] = "MEASURED"
            mkey = key(row)
            if mkey in measured:
                raise ValueError("Duplicate model-bank measurement")
            measured[mkey] = row
    if len(measured) != 160 * complete:
        raise ValueError("Incomplete model-bank grid")
    all_rows = []
    for coverage in read(output / "evaluation_coverage.csv"):
        mkey = key(coverage)
        m = measured.get(mkey, {})
        c = controls.get(mkey, {})
        model = models[(coverage["method"], coverage["training_family"],
                        str(coverage["adaptation_seed"]))]
        bank = banks[(coverage["evaluation_family"], float(coverage["evaluation_severity"]),
                      int(coverage["evaluation_seed"]))]
        row = {field: coverage.get(field, "") for field in FIELDS}
        row["training_severity"] = model["training_severity"] or "1.0"
        if row["method"] == "Frozen":
            row["adaptation_seed"] = "none"
        row["prediction_status"] = row["reward_status"] = "NOT_RUN"
        row["control_status"] = "REUSED_VERIFIED" if c else "NOT_EVALUATED"
        row.update(checkpoint_sha256=model["snapshot_sha256"], bank_sha256=bank["sha256"])
        for field in (*METRICS, "h1_transitions", "h3_windows"):
            row[field] = m.get(field, "")
        for field in ("episode_return", "frozen_return", "frozen_relative_gain"):
            row[field] = c.get(field, "")
        if m:
            row["prediction_status"] = row["reward_status"] = "MEASURED"
        all_rows.append(row)
    if len(all_rows) != 4000:
        raise ValueError("Unified table must have 4000 model-bank rows")
    return all_rows, complete


def summaries(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["training_family"], row["evaluation_family"],
                float(row["evaluation_severity"]))].append(row)
    result = []
    for (method, train, family, severity), values in sorted(groups.items()):
        item = dict(method=method, training_family=train, evaluation_family=family,
                    evaluation_severity=severity,
                    adaptation_seed_count=len({r["adaptation_seed"] for r in values}),
                    measured_bank_rows=sum(r["prediction_status"] == "MEASURED" for r in values),
                    control_episode_rows=sum(r["control_status"] == "REUSED_VERIFIED"
                                             for r in values))
        for field in (*METRICS, "episode_return", "frozen_relative_gain"):
            valid = [float(r[field]) for r in values if r[field] != ""]
            item[field] = float(np.mean(valid)) if valid else ""
        result.append(item)
    return result


def paired(rows: list[dict]) -> list[dict]:
    lookup = {key(row): row for row in rows}
    output = []
    for train in FAMILIES:
        for family in FAMILIES:
            for severity in SEVERITIES:
                for arm in ("D", "DQ"):
                    for metric in (*METRICS, "episode_return"):
                        differences = []
                        seed_means = []
                        per_adaptation = []
                        for adapt in (42000001, 42000002, 42000003):
                            values = []
                            for seed in range(43000001, 43000021):
                                a = lookup[(f"{arm}-Adam", train, str(adapt), family, severity, seed)]
                                s = lookup[(f"{arm}-SAM", train, str(adapt), family, severity, seed)]
                                if a[metric] != "" and s[metric] != "":
                                    values.append(float(s[metric]) - float(a[metric]))
                            if values:
                                differences.extend(values)
                                seed_means.append(float(np.mean(values)))
                                per_adaptation.append(values)
                        if not differences:
                            continue
                        if len(seed_means) != 3 or len(differences) != 60:
                            raise ValueError("Partial paired comparison must remain unreported")
                        array = np.asarray(per_adaptation)
                        rng = np.random.default_rng(17)
                        adaptation_draw = rng.integers(0, 3, size=(3000, 3, 1))
                        evaluation_draw = rng.integers(0, 20, size=(3000, 3, 20))
                        boot = array[adaptation_draw, evaluation_draw].mean(axis=(1, 2))
                        ci_low, ci_high = np.quantile(boot, (.025, .975))
                        output.append(dict(training_family=train, evaluation_family=family,
                                           evaluation_severity=severity, arm=arm, metric=metric,
                                           sam_minus_adam=float(np.mean(seed_means)),
                                           ci95_low=float(ci_low), ci95_high=float(ci_high),
                                           adaptation_seed_differences=json.dumps(seed_means),
                                           adaptation_seed_count=3,
                                           matched_evaluation_seeds=20,
                                           status="MEASURED" if metric != "episode_return"
                                           else "REUSED_VERIFIED"))
    return output


def plot_matrix(summary: list[dict], metric: str, output: Path, title: str,
                *, relative: bool = False) -> None:
    labels = ["Frozen", *[f"{family.split('_')[0]} | {method}" for family in FAMILIES
                         for method in METHODS[1:]]]
    matrix = np.full((9, 8), np.nan)
    frozen = {(r["evaluation_family"], float(r["evaluation_severity"])): r
              for r in summary if r["method"] == "Frozen"}
    for j, (family, severity) in enumerate((f, s) for f in FAMILIES for s in SEVERITIES):
        for i, row in enumerate(summary):
            if row["evaluation_family"] != family or float(row["evaluation_severity"]) != severity:
                continue
            if row[metric] == "":
                continue
            if row["method"] == "Frozen":
                index = 0
            else:
                index = 1 + FAMILIES.index(row["training_family"]) * 4 + METHODS[1:].index(row["method"])
            value = float(row[metric])
            if relative:
                baseline = frozen[(family, severity)][metric]
                if baseline == "":
                    continue
                value = 100 * (value / float(baseline) - 1)
            matrix[index, j] = value
    fig, ax = plt.subplots(figsize=(13, 5.6), constrained_layout=True)
    cmap = plt.get_cmap("viridis" if not relative else "coolwarm").copy()
    cmap.set_bad("#e2e2e2")
    im = ax.imshow(matrix, aspect="auto", cmap=cmap)
    ax.set_xticks(range(8), [f"{f.split('_')[0]} x{s:g}" for f in FAMILIES for s in SEVERITIES],
                  rotation=30, ha="right")
    ax.set_yticks(range(9), labels)
    ax.set_title(title + " | gray = not measured")
    fig.colorbar(im, ax=ax, label="% vs Frozen" if relative else metric)
    fig.savefig(output.with_suffix(".png"), dpi=210)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def plot_control(summary: list[dict], output: Path, *, gain: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for ax, family in zip(axes, FAMILIES):
        for method in METHODS:
            if gain and method == "Frozen":
                continue
            selected = [r for r in summary if r["evaluation_family"] == family and
                        (r["method"] == "Frozen" or r["training_family"] == family)
                        and r["method"] == method]
            field = "frozen_relative_gain" if gain else "episode_return"
            selected.sort(key=lambda r: float(r["evaluation_severity"]))
            if len(selected) != 4 or any(r[field] == "" for r in selected):
                raise ValueError("Incomplete reused control comparison")
            ax.plot([float(r["evaluation_severity"]) for r in selected],
                    [float(r[field]) for r in selected], marker="o", label=method)
        ax.set_title(f"Evaluate {family.replace('_', ' ')} | adapted same family x1.5")
        ax.set_xlabel("Evaluation physics multiplier")
        ax.set_ylabel("Frozen-relative episode return" if gain else "Episode return")
        if not gain:
            ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(output.with_suffix(".png"), dpi=210)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def plot_paired_prediction(comparisons: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), constrained_layout=True)
    for i, train in enumerate(FAMILIES):
        for j, arm in enumerate(("D", "DQ")):
            ax = axes[i, j]
            for metric, color, offset in (("h1_mse", "#2271b2", -.09),
                                          ("h3_mse", "#ba4938", .09)):
                selected = [r for r in comparisons if r["training_family"] == train and
                            r["arm"] == arm and r["metric"] == metric]
                selected.sort(key=lambda r: (FAMILIES.index(r["evaluation_family"]),
                                             float(r["evaluation_severity"])))
                if len(selected) != 8:
                    raise ValueError("Incomplete paired prediction comparison")
                scale = 1e4
                ax.plot(np.arange(8) + offset,
                        [scale * r["sam_minus_adam"] for r in selected],
                        color=color, marker="D", label=metric.upper())
                for x, row in enumerate(selected):
                    vals = np.array(json.loads(row["adaptation_seed_differences"])) * scale
                    ax.scatter(np.repeat(x + offset, 3), vals, color=color, s=12, alpha=.5)
            ax.axhline(0, color=".45", linewidth=.8)
            ax.axvline(3.5, color=".75", linewidth=.8)
            ax.set_xticks(range(8), [f"{f.split('_')[0]} x{s:g}" for f in FAMILIES
                                     for s in SEVERITIES], rotation=40, ha="right")
            ax.set_ylabel("SAM − Adam MSE (×10⁻⁴)")
            ax.set_title(f"Train {train.replace('_', ' ')} x1.5 | {arm}")
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=.2)
    fig.savefig(output.with_suffix(".png"), dpi=210)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def plot_absolute_prediction(summary: list[dict], metric: str, output: Path) -> None:
    """Show Adam and SAM MSE directly on each matched physical evaluation bank."""
    lookup = {(r["method"], r["training_family"], r["evaluation_family"],
               float(r["evaluation_severity"])): r for r in summary}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), constrained_layout=True)
    colors = {"D": "#2166ac", "DQ": "#b35806"}
    for i, train in enumerate(FAMILIES):
        for j, evaluation in enumerate(FAMILIES):
            ax = axes[i, j]
            frozen = [lookup[("Frozen", "nominal", evaluation, s)] for s in SEVERITIES]
            ax.plot(SEVERITIES, [float(r[metric]) * 1e3 for r in frozen],
                    color="#555555", linestyle=":", marker="x", label="Frozen")
            for arm in ("D", "DQ"):
                for optimizer, linestyle, marker in (("Adam", "-", "o"),
                                                     ("SAM", "--", "s")):
                    method = f"{arm}-{optimizer}"
                    selected = [lookup[(method, train, evaluation, s)] for s in SEVERITIES]
                    if any(r[metric] == "" for r in selected):
                        raise ValueError(f"Incomplete absolute MSE curve: {method}")
                    ax.plot(SEVERITIES, [float(r[metric]) * 1e3 for r in selected],
                            color=colors[arm], linestyle=linestyle, marker=marker,
                            linewidth=1.8, markersize=5, label=method)
            ax.set_title(f"Train {train.replace('_', ' ')} ×1.5  →  "
                         f"evaluate {evaluation.replace('_', ' ')}")
            ax.set_xticks(SEVERITIES, [f"×{s:g}" for s in SEVERITIES])
            ax.set_xlabel("Evaluation physics")
            ax.set_ylabel(f"{metric[:2].upper()} latent MSE (×10⁻³)")
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle("Absolute prediction error on matched frozen-policy banks "
                 "(three adaptation seeds; panel-specific y scales)", fontsize=12)
    fig.savefig(output.with_suffix(".png"), dpi=210)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def plot_prediction_control(summary: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    colors = {"D-Adam": "#2271b2", "D-SAM": "#ba4938",
              "DQ-Adam": "#2d8050", "DQ-SAM": "#965fb0"}
    for ax, metric in zip(axes, ("h1_mse", "h3_mse")):
        for method in METHODS[1:]:
            selected = [r for r in summary if r["method"] == method and
                        r["training_family"] == r["evaluation_family"] and
                        r[metric] != "" and r["episode_return"] != ""]
            for family, marker in ((FAMILIES[0], "o"), (FAMILIES[1], "s")):
                points = [r for r in selected if r["training_family"] == family]
                ax.scatter([float(r[metric]) for r in points],
                           [float(r["episode_return"]) for r in points],
                           color=colors[method], marker=marker, s=40,
                           label=f"{method} | {family.split('_')[0]}")
        ax.set_xlabel(metric.upper() + " (latent units²)")
        ax.set_ylabel("Mean closed-loop episode return")
        ax.set_title("Within-family matched condition means")
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.savefig(output.with_suffix(".png"), dpi=210)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def plot_nominal_retention(summary: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    for i, family in enumerate(FAMILIES):
        for j, (metric, label) in enumerate((("h1_mse", "H1 latent MSE"),
                                              ("episode_return", "Closed-loop return"))):
            ax = axes[i, j]
            for method in METHODS:
                train = "nominal" if method == "Frozen" else family
                points = {float(r["evaluation_severity"]): r for r in summary
                          if r["method"] == method and r["training_family"] == train and
                          r["evaluation_family"] == family and
                          float(r["evaluation_severity"]) in (1., 1.5)}
                if len(points) != 2 or any(points[s][metric] == "" for s in (1., 1.5)):
                    raise ValueError("Incomplete nominal/same-shift comparison")
                ax.scatter(float(points[1.][metric]), float(points[1.5][metric]),
                           label=method, s=50)
            ax.set_xlabel("Evaluate nominal x1.0: " + label)
            ax.set_ylabel("Evaluate adapted physics x1.5: " + label)
            ax.set_title(f"Train {family.replace('_', ' ')} x1.5")
            ax.grid(alpha=.2)
            if i == 0 and j == 1:
                ax.legend(fontsize=8)
    fig.savefig(output.with_suffix(".png"), dpi=210)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(
        "results/nsgym/cross-dynamics-prediction-reward-control-v1"))
    parser.add_argument("--analysis-name", default="analysis")
    parser.add_argument("--no-promote", action="store_true",
                        help="Keep original root tables, figures, and manifest intact")
    args = parser.parse_args()
    root = args.output.resolve()
    rows, completed = merge(root)
    if not args.analysis_name.startswith("analysis") or "/" in args.analysis_name:
        raise ValueError("analysis-name must be a single analysis* directory")
    result = root / args.analysis_name
    if result.exists():
        raise FileExistsError(f"Refusing to overwrite existing analysis: {result}")
    result.mkdir()
    figures = result / "figures"
    figures.mkdir()
    write(result / "unified_metrics.csv", rows, FIELDS)
    coverage_fields = ("method", "training_family", "adaptation_seed",
                       "evaluation_family", "evaluation_severity", "evaluation_seed",
                       "prediction_status", "reward_status", "control_status")
    if not args.no_promote:
        write(root / "evaluation_coverage.csv", rows, coverage_fields)
    measured = [r for r in rows if r["prediction_status"] == "MEASURED"]
    write(result / "raw_prediction.csv", measured,
          [*FIELDS[:9], "h1_mse", "h3_mse", "h1_transitions", "h3_windows"])
    write(result / "raw_reward_prediction.csv", measured,
          [*FIELDS[:9], "reward_mae", "reward_mse", "reward_bias", "h1_transitions"])
    summary = summaries(rows)
    write(result / "condition_summary.csv", summary, list(summary[0]))
    comparisons = paired(rows)
    write(result / "paired_sam_adam.csv", comparisons,
          list(comparisons[0]) if comparisons else ["training_family", "evaluation_family",
                                                "evaluation_severity", "arm", "metric",
                                                "sam_minus_adam", "ci95_low", "ci95_high",
                                                "adaptation_seed_differences",
                                                "adaptation_seed_count", "matched_evaluation_seeds", "status"])
    frozen_relative = [r for r in rows if r["control_status"] == "REUSED_VERIFIED" and
                       r["method"] != "Frozen"]
    write(result / "frozen_relative.csv", frozen_relative, FIELDS)
    plot_control(summary, figures / "06_control_return", gain=False)
    plot_control(summary, figures / "07_frozen_relative_gain", gain=True)
    if completed == 25:
        plot_matrix(summary, "h1_mse", figures / "01_h1_heatmap", "H1 latent MSE")
        plot_matrix(summary, "h3_mse", figures / "02_h3_heatmap", "H3 latent MSE")
        for metric, name in (("h1_mse", "03_h1_vs_frozen"),
                             ("h3_mse", "03_h3_vs_frozen"),
                             ("reward_mae", "05_reward_mae")):
            plot_matrix(summary, metric, figures / name,
                        metric.replace("_", " ").upper(), relative=name.endswith("vs_frozen"))
        plot_paired_prediction(comparisons, figures / "04_paired_sam_minus_adam_prediction")
        plot_absolute_prediction(summary, "h1_mse", figures / "10_absolute_h1_mse")
        plot_absolute_prediction(summary, "h3_mse", figures / "11_absolute_h3_mse")
        plot_prediction_control(summary, figures / "08_prediction_vs_control")
        plot_nominal_retention(summary, figures / "09_nominal_retention")
    manifest = {"status": "PASS" if completed == 25 else "PARTIAL",
                "completed_checkpoints": completed, "expected_checkpoints": 25,
                "measured_model_bank_rows": len(measured), "expected_model_bank_rows": 4000,
                "reused_control_rows": 2080, "cross_family_control": "NOT_EVALUATED",
                "source_hashes": {name: digest(root / name) for name in
                                  ("manifest.json", "checkpoint_inventory.csv",
                                   "bank_inventory.csv", "raw_control_reused.csv")},
                "available_figures": sorted(p.name for p in figures.glob("*.png"))}
    (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = [
        "# Cross-dynamics prediction, reward, and control comparison",
        "",
        f"Status: **{manifest['status']}**; measured checkpoints: **{completed}/25**; "
        f"matched model-bank rows: **{len(measured)}/4000**.",
        "",
        "## Protocol and reductions",
        "",
        "The 24 adapted checkpoints were trained at physical severity x1.5. One nominal "
        "checkpoint is evaluated once per bank, without adaptation-seed replication. All "
        "models use the same frozen-policy observation/action/reward trajectory within an "
        "evaluation condition and seed (20 seeds per condition). Each NPZ is one episode.",
        "",
        "H1 is mean squared latent error for all T transitions. H3 recursively applies "
        "model.next to three consecutive recorded actions and compares to encoded "
        "observation t+3 for all T-2 valid windows. The immediate reward prediction is "
        "two_hot_inv(model.reward(encoder(o_t), a_t)); MAE, MSE and bias use its difference "
        "from the aligned environment reward. The frozen encoder and reward head have "
        "been verified unchanged across all 24 snapshots. Historical five-seed H1/H3 "
        "CSVs may use a different start stride; their means are not merged into this "
        "all-transition table.",
        "",
        "Control returns are reused from the completed native-MPC cross-severity "
        "evaluation. Opposite-family closed-loop control was not evaluated. Frozen "
        "returns are not duplicated as independent adaptation runs. Prediction and reward "
        "are read-only; no online learning or simulator calls occur.",
        "",
        "## Available results",
        "",
        "The existing control data contain 1,920 adapted and 160 Frozen episodes. "
        "DQ-SAM has higher mean return than DQ-Adam in 6/8 within-family evaluation "
        "conditions; the matched damping x2.0 difference is +161.3 (reported hierarchical "
        "95% interval +22.0 to +304.5). Dynamics-only SAM does not show the same pattern. "
        "Nominal return retention is below Frozen for all four adapted methods, especially "
        "after torso-mass adaptation.",
        "",
        ("All 25 checkpoints have matched H1/H3 and immediate-reward measurements "
         "across both evaluation families and four severities. Read condition_summary.csv "
         "and paired_sam_adam.csv for numerical comparisons. Seed-level paired differences "
         "are reported without treating 60 episodes as 60 trained models."
         if completed == 25 else
         "Prediction and reward tables are incomplete in this output. Each row retains "
         "its measurement status; missing model-bank values are not inferred from control "
         "return or prior same-shift CSVs."),
        "",
        "## Interpretation limits",
        "",
        "Prediction MSE, immediate reward error, parameter-space sharpness, and closed-loop "
        "MPC return are different outcomes. Frozen-policy banks match the distribution "
        "across models within an evaluation condition; different physical conditions "
        "still induce different bank state/action distributions. The reward head receives "
        "the current encoded state and action, so one-step predictions should agree across "
        "adapted checkpoints when the encoder/reward head are unchanged; multi-step "
        "imagined reward may differ through the predictor. Only three adaptation seeds "
        "support exploratory uncertainty. No causal flatness-to-control conclusion follows.",
        "",
        "## Commands",
        "",
        "```bash",
        "python experiments/nsgym/scripts/run_cross_prediction_reward.py audit",
        "python -u experiments/nsgym/scripts/run_cross_prediction_reward.py evaluate",
        "python experiments/nsgym/scripts/analyze_cross_prediction_reward.py",
        "```",
    ]
    (result / "ANALYSIS.md").write_text("\n".join(report) + "\n")
    if not args.no_promote:
        for name in ("raw_prediction.csv", "raw_reward_prediction.csv", "unified_metrics.csv",
                     "condition_summary.csv", "paired_sam_adam.csv", "frozen_relative.csv"):
            shutil.copy2(result / name, root / name)
        root_figures = root / "figures"
        root_figures.mkdir(exist_ok=True)
        for source in figures.iterdir():
            shutil.copy2(source, root_figures / source.name)
        shutil.copy2(result / "ANALYSIS.md", root / "ANALYSIS.md")
        root_manifest = json.loads((root / "manifest.json").read_text())
        root_manifest.update(overall_status=manifest["status"],
                             prediction_status="MEASURED" if completed == 25 else "NOT_RUN",
                             reward_status="MEASURED" if completed == 25 else "NOT_RUN",
                             completed_checkpoints=completed,
                             measured_model_bank_rows=len(measured),
                             analysis_directory=result.name)
        (root / "manifest.json").write_text(json.dumps(root_manifest, indent=2) + "\n")
    print(f"{manifest['status']} {completed}/25 checkpoints, {len(measured)}/4000 bank rows")


if __name__ == "__main__":
    main()

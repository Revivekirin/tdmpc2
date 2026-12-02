"""Descriptive plots and stream-level summaries for completed flatness runs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..checkpoints import file_sha256


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_report(root: Path, completed: list[dict]) -> dict:
    """Read only verified run outputs; write new derived files below root."""
    data, traces = [], []
    for run in completed:
        directory = root / run["directory"]
        import json
        manifest = json.loads((directory / "manifest.json").read_text())
        inputs = [(manifest["checkpoint"], manifest["checkpoint_sha256"]),
                  (manifest["calibration_bank"]["path"], manifest["calibration_bank"]["sha256"])]
        inputs.extend((item["path"], item["sha256"]) for item in manifest["heldout_banks"])
        inputs.extend(manifest["source_sha256"].items())
        for path, expected in inputs:
            source = Path(path)
            if not source.is_file() or file_sha256(source) != expected:
                raise ValueError(f"Run input hash mismatch: {source}")
        measurement_path = directory / "measurements.csv"
        trace_path = directory / "ascent_trace.csv"
        if (file_sha256(measurement_path) != manifest["csv_sha256"] or
                file_sha256(trace_path) != manifest["ascent_trace_sha256"]):
            raise ValueError(f"Run output hash mismatch: {directory}")
        frame = pd.read_csv(measurement_path)
        trace = pd.read_csv(trace_path)
        for table in (frame, trace):
            table["model"] = run["model"]
            table["calibration_condition"] = run["calibration"]
        data.append(frame)
        traces.append(trace)
    rows = pd.concat(data, ignore_index=True)
    ascent = pd.concat(traces, ignore_index=True)
    rows["bank_condition"] = rows["bank"].str.split("_").str[0]
    rows["evaluation_seed"] = rows["bank"].str.rsplit("_", n=1).str[-1].astype(int)
    rows["absolute_loss_change"] = rows["signed_loss_change"].abs()
    keys = ["model", "calibration_condition", "bank_condition", "radius", "perturbation_kind"]
    per_seed = rows.groupby(keys, as_index=False).agg(
        base_loss=("base_loss", "mean"), perturbed_loss=("perturbed_loss", "mean"),
        signed_loss_change=("signed_loss_change", "mean"),
        absolute_loss_change=("absolute_loss_change", "mean"),
        gradient_sensitivity=("gradient_sensitivity", "first"),
        base_calibration_loss=("base_calibration_loss", "first"),
        optimized_calibration_loss=("optimized_calibration_loss", "first"),
        bank_seeds=("evaluation_seed", "nunique"), rows=("bank", "count"))
    per_seed.to_csv(root / "per_adaptation_seed.csv", index=False)
    adapted = per_seed[per_seed.model != "frozen"]
    across = adapted.groupby(keys[1:], as_index=False).agg(
        mean_signed_change=("signed_loss_change", "mean"),
        min_signed_change=("signed_loss_change", "min"),
        max_signed_change=("signed_loss_change", "max"),
        mean_absolute_change=("absolute_loss_change", "mean"),
        adaptation_streams=("model", "nunique"))
    across.to_csv(root / "across_adaptation_seeds.csv", index=False)
    random = rows[rows.perturbation_kind == "random"]
    pair_keys = ["model", "calibration_condition", "bank", "bank_condition",
                 "evaluation_seed", "radius", "direction"]
    paired_signs = random.pivot(index=pair_keys, columns="sign",
                                values=["perturbed_loss", "actual_radius"])
    paired_signs.columns = [f"{name}_{sign:+d}" for name, sign in paired_signs.columns]
    paired_signs = paired_signs.reset_index()
    baselines = rows[rows.perturbation_kind == "baseline"][["model", "calibration_condition",
        "bank", "base_loss"]].drop_duplicates()
    paired_signs = paired_signs.merge(baselines, on=["model", "calibration_condition", "bank"],
                                      validate="many_to_one")
    paired_signs["odd_response"] = (paired_signs["perturbed_loss_+1"] -
                                     paired_signs["perturbed_loss_-1"]) / 2
    paired_signs["even_response"] = (paired_signs["perturbed_loss_+1"] +
                                      paired_signs["perturbed_loss_-1"]) / 2 - paired_signs.base_loss
    paired_signs["norm_difference"] = (paired_signs["actual_radius_+1"] -
                                        paired_signs["actual_radius_-1"]).abs()
    paired_signs.to_csv(root / "symmetric_response.csv", index=False)

    models = ["frozen", "dynamics_only_42000001", "dynamics_only_42000002",
              "dynamics_only_42000003"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, model in zip(axes.flat, models):
        for (cal, bank, kind), group in per_seed[(per_seed.model == model) &
                 (per_seed.perturbation_kind != "baseline")].groupby(
                     ["calibration_condition", "bank_condition", "perturbation_kind"]):
            ax.plot([0, *group.radius], [group.base_loss.iloc[0], *group.perturbed_loss], marker="o",
                    label=f"{cal} cal / {bank} eval / {kind}")
        ax.set(title=model, xlabel="scaled radius", ylabel="latent MSE")
        ax.legend(fontsize=6)
    _save(fig, root / "loss_vs_radius.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, bank in zip(axes, ("nominal", "shifted")):
        sub = per_seed[(per_seed.bank_condition == bank) &
                       (per_seed.perturbation_kind == "optimized")]
        for (model, cal), group in sub.groupby(["model", "calibration_condition"]):
            ax.plot([0, *group.radius], [0, *group.signed_loss_change], marker="o",
                    label=f"{model} / {cal} cal")
        ax.axhline(0, color="black", linewidth=.6)
        ax.set(title=f"{bank} held-out", xlabel="scaled radius", ylabel="optimized held-out ΔMSE")
        ax.legend(fontsize=6)
    _save(fig, root / "sharpness_vs_radius.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, bank in zip(axes, ("nominal", "shifted")):
        sub = random[(random.bank_condition == bank) & (random.calibration_condition == bank)]
        for model, group in sub.groupby("model"):
            ax.scatter(group.radius, group.signed_loss_change, s=5, alpha=.3, label=model)
        ax.axhline(0, color="black", linewidth=.6)
        ax.set(title=f"{bank} random ± directions", xlabel="scaled radius", ylabel="held-out ΔMSE")
        ax.legend(fontsize=7)
    _save(fig, root / "random_direction_distributions.png")

    for condition in ("nominal", "shifted"):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for ax, model in zip(axes.flat, models):
            sub = ascent[(ascent.model == model) & (ascent.calibration_condition == condition)]
            for (radius, start), group in sub.groupby(["radius", "start"]):
                ax.plot(group.iteration, group.calibration_loss, alpha=.6,
                        label=f"r={radius:g} start={start}")
            ax.set(title=f"{model}: {condition} calibration", xlabel="ascent step",
                   ylabel="calibration MSE")
            ax.legend(fontsize=6)
        _save(fig, root / f"ascent_convergence_{condition}.png")

    paired = rows.pivot_table(index=["model", "calibration_condition", "radius",
        "perturbation_kind", "direction", "sign", "evaluation_seed"],
        columns="bank_condition", values="signed_loss_change").reset_index()
    paired = paired.dropna(subset=["nominal", "shifted"])
    fig, ax = plt.subplots(figsize=(6, 6))
    for model, group in paired[paired.perturbation_kind != "baseline"].groupby("model"):
        ax.scatter(group.nominal, group.shifted, s=9, alpha=.5, label=model)
    ax.axhline(0, color="black", linewidth=.6)
    ax.axvline(0, color="black", linewidth=.6)
    ax.set(xlabel="nominal held-out ΔMSE", ylabel="shifted held-out ΔMSE",
           title="Same perturbation, matched evaluation seed")
    ax.legend(fontsize=7)
    _save(fig, root / "nominal_vs_shifted_sensitivity.png")
    return {name: file_sha256(root / name) for name in (
        "per_adaptation_seed.csv", "across_adaptation_seeds.csv", "symmetric_response.csv",
        "loss_vs_radius.png",
        "sharpness_vs_radius.png", "random_direction_distributions.png",
        "ascent_convergence_nominal.png", "ascent_convergence_shifted.png",
        "nominal_vs_shifted_sensitivity.png")}

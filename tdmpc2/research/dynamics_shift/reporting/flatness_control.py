"""Descriptive paired-return figures for completed predictor interventions."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..checkpoints import file_sha256


def build_control_report(root: Path, rows: list[dict]) -> dict[str, str]:
    if len(rows) != 160:
        raise ValueError("Expected the complete four-model paired control grid")
    frame = pd.DataFrame(rows)
    if frame.groupby(["model", "condition", "evaluation_seed"]).size().ne(4).any():
        raise ValueError("Unpaired control directions")
    if frame.groupby(["model", "condition", "evaluation_seed"])[
            "initial_observation_sha256"].nunique().ne(1).any():
        raise ValueError("Paired initial observations differ")
    summary = frame.groupby(["model", "condition", "direction"], as_index=False).agg(
        baseline_return=("baseline_return", "mean"),
        perturbed_return=("episode_return", "mean"),
        mean_paired_delta_return=("paired_delta_return", "mean"),
        sd_paired_delta_return=("paired_delta_return", "std"),
        mean_fixed_bank_loss_change=("fixed_bank_loss_change", "mean"),
        evaluation_seeds=("evaluation_seed", "nunique"))
    summary_path = root / "control_summary.csv"
    summary.to_csv(summary_path, index=False)
    perturbed = frame[frame.direction != "baseline"]
    output = [summary_path]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, condition in zip(axes, ("nominal", "shifted")):
        for direction, group in perturbed[perturbed.condition == condition].groupby("direction"):
            ax.scatter(group.fixed_bank_loss_change, group.paired_delta_return,
                       label=direction, s=20, alpha=.65)
        ax.axhline(0, color="black", linewidth=.6)
        ax.set(title=condition, xlabel="fixed-bank Δ latent MSE",
               ylabel="paired Δ episode return")
        ax.legend(fontsize=7)
    fig.tight_layout()
    path = root / "loss_vs_return.png"; fig.savefig(path, dpi=160); plt.close(fig); output.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, condition in zip(axes, ("nominal", "shifted")):
        part = perturbed[perturbed.condition == condition]
        keys = [(m, d) for m in sorted(part.model.unique()) for d in
                ("random_plus", "random_minus", "optimized_shifted")]
        for index, (model, direction) in enumerate(keys):
            values = part[(part.model == model) & (part.direction == direction)]
            ax.scatter([index] * len(values), values.paired_delta_return, s=18, alpha=.7)
            ax.plot(index, values.paired_delta_return.mean(), "k_", markersize=12)
        ax.axhline(0, color="black", linewidth=.6)
        ax.set(title=condition, xticks=list(range(len(keys))),
               xticklabels=[f"{m.replace('dynamics_only_', 'D')}\n{d}" for m,d in keys],
               ylabel="paired Δ episode return")
        ax.tick_params(axis="x", labelrotation=60, labelsize=6)
    fig.tight_layout()
    path = root / "paired_return_effects.png"; fig.savefig(path, dpi=160); plt.close(fig); output.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, condition in zip(axes, ("nominal", "shifted")):
        part = summary[(summary.condition == condition) & (summary.direction != "baseline")]
        for direction, group in part.groupby("direction"):
            ax.plot(group.model, group.mean_paired_delta_return, marker="o", label=direction)
        ax.axhline(0, color="black", linewidth=.6)
        ax.set(title=condition, ylabel="mean paired Δ return", xlabel="checkpoint")
        ax.tick_params(axis="x", labelrotation=25, labelsize=7)
        ax.legend(fontsize=7)
    fig.tight_layout()
    path = root / "frozen_vs_adapted_return.png"; fig.savefig(path, dpi=160); plt.close(fig); output.append(path)

    matched = perturbed.pivot(index=["model", "evaluation_seed", "direction"],
                              columns="condition", values="paired_delta_return").reset_index()
    fig, ax = plt.subplots(figsize=(6, 5))
    for direction, group in matched.groupby("direction"):
        ax.scatter(group.nominal, group.shifted, label=direction, s=22, alpha=.7)
    ax.axhline(0, color="black", linewidth=.6); ax.axvline(0, color="black", linewidth=.6)
    ax.set(xlabel="nominal paired Δ return", ylabel="shifted paired Δ return",
           title="Same checkpoint, seed and perturbation")
    ax.legend(fontsize=7); fig.tight_layout()
    path = root / "environment_dependent_return.png"; fig.savefig(path, dpi=160); plt.close(fig); output.append(path)
    return {path.name: file_sha256(path) for path in output}

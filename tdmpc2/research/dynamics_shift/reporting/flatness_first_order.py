"""Descriptive first-order and symmetric-response figures; no control claims."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..checkpoints import file_sha256


def build_first_order_report(root: Path) -> dict:
    completion = json.loads((root / "completion.json").read_text())
    source = root / "first_order_curvature.csv"
    if completion["status"] != "PASS" or file_sha256(source) != completion["first_order_csv_sha256"]:
        raise ValueError("First-order source is incomplete or changed")
    rows = pd.read_csv(source)
    if len(rows) != 160:
        raise ValueError("Expected complete model, calibration and bank grid")
    keys = ["model", "calibration_condition", "bank_condition", "direction_kind"]
    summary = rows.groupby(keys, as_index=False).agg(
        baseline_loss=("base_loss", "mean"), observed_plus_change=("plus_change", "mean"),
        first_order_term=("first_order_term", "mean"),
        even_response=("even_response", "mean"),
        odd_nonlinear_residual=("odd_nonlinear_residual", "mean"),
        gradient_norm=("geometry_gradient_norm", "mean"),
        evaluation_seeds=("evaluation_seed", "nunique"))
    summary_path = root / "first_order_summary.csv"
    summary.to_csv(summary_path, index=False)

    matched = summary[summary.calibration_condition == summary.bank_condition]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, condition in zip(axes, ("nominal", "shifted")):
        selected = matched[matched.bank_condition == condition]
        labels = [f"{row.model.replace('dynamics_only_', 'D')}\n{row.direction_kind}"
                  for row in selected.itertuples()]
        positions = range(len(selected))
        ax.bar(positions, selected.first_order_term, label="first-order term")
        ax.bar(positions, selected.even_response, bottom=selected.first_order_term,
               label="symmetric even response")
        ax.bar(positions, selected.odd_nonlinear_residual,
               bottom=selected.first_order_term + selected.even_response,
               label="odd nonlinear residual")
        ax.plot(positions, selected.observed_plus_change, "k.", label="observed + change")
        ax.set(title=condition, xticks=list(positions), xticklabels=labels,
               ylabel="held-out Δ latent MSE")
        ax.tick_params(axis="x", labelrotation=45)
        ax.legend(fontsize=7)
    fig.tight_layout()
    contribution = root / "first_order_contributions.png"
    fig.savefig(contribution, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kind in zip(axes, ("random", "optimized")):
        subset = rows[rows.direction_kind == kind]
        for condition, group in subset.groupby("bank_condition"):
            ax.scatter(group.first_order_term, group.plus_change, s=12, alpha=.6,
                       label=condition)
        low = min(subset.first_order_term.min(), subset.plus_change.min())
        high = max(subset.first_order_term.max(), subset.plus_change.max())
        ax.plot([low, high], [low, high], "k--", linewidth=.7)
        ax.set(title=kind, xlabel="first-order directional term", ylabel="observed + ΔMSE")
        ax.legend(fontsize=7)
    fig.tight_layout()
    comparison = root / "first_order_vs_observed.png"
    fig.savefig(comparison, dpi=160)
    plt.close(fig)
    return {path.name: file_sha256(path) for path in (summary_path, contribution, comparison)}

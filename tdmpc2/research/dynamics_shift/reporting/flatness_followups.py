"""Descriptive figures for fixed-path and matched-loss HalfCheetah studies."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..checkpoints import file_sha256
from ..flatness_followups import RADII, PATHS, SEEDS


def _frame(rows):
    frame = pd.DataFrame(rows)
    for name in ("radius", "fixed_bank_base_loss", "fixed_bank_loss_change",
                 "episode_return", "baseline_return", "paired_delta_return"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame["evaluation_seed"] = pd.to_numeric(frame["evaluation_seed"])
    return frame


def _save(fig, root, name, files):
    path = root / name
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    files.append(path)


def e1_report(root: Path, rows: list[dict]) -> dict[str, str]:
    frame = _frame(rows)
    if len(frame) != 760 or frame.groupby(
            ["model", "condition", "evaluation_seed", "direction", "radius"]).size().ne(1).any():
        raise ValueError("E1 complete fixed-path grid required")
    baseline = frame[frame.direction == "baseline"].copy()
    measured = frame[frame.direction != "baseline"].copy()
    measured = pd.concat([measured] + [baseline.assign(direction=direction)
                         for direction in PATHS], ignore_index=True)
    measured["return_retention"] = measured.episode_return / measured.baseline_return
    summary = measured.groupby(["model", "condition", "direction", "radius"],
        as_index=False).agg(base_loss=("fixed_bank_base_loss", "mean"),
            delta_mse=("fixed_bank_loss_change", "mean"),
            baseline_return=("baseline_return", "mean"),
            paired_delta_return=("paired_delta_return", "mean"),
            sd_paired_delta_return=("paired_delta_return", "std"),
            return_retention=("return_retention", "mean"),
            seeds=("evaluation_seed", "nunique"))
    files = []
    path = root / "radius_summary.csv"; summary.to_csv(path, index=False); files.append(path)
    onset = []
    for (model, condition, direction), group in measured.groupby(["model","condition","direction"]):
        first = None
        for radius in RADII[1:]:
            part = group[group.radius == radius]
            if len(part) != len(SEEDS) or part.status.ne("PASS").any():
                first = radius; break
            if (part.episode_return.mean() < .9 * part.baseline_return.mean() or
                    (part.episode_return < .5 * part.baseline_return).any()):
                first = radius; break
        onset.append(dict(model=model, condition=condition, direction=direction,
            criterion="mean return < 90% baseline OR any seed return < 50% baseline",
            first_failing_tested_radius=first if first is not None else "NOT_OBSERVED"))
    path = root / "operational_onset.csv"; pd.DataFrame(onset).to_csv(path,index=False); files.append(path)

    for y, filename, ylabel in (("delta_mse","delta_mse_vs_radius.png","fixed-bank Δ latent MSE"),
                                ("paired_delta_return","delta_return_vs_radius.png","paired Δ return"),
                                ("return_retention","return_retention_vs_radius.png","return / own baseline")):
        fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
        for i, condition in enumerate(("nominal","shifted")):
            for j, model in enumerate(("frozen","dynamics_only_42000001",
                                       "dynamics_only_42000002","dynamics_only_42000003")):
                ax = axes[i,j]
                part = summary[(summary.condition==condition)&(summary.model==model)]
                for direction in PATHS:
                    subset=part[part.direction==direction].sort_values("radius")
                    ax.plot(subset.radius, subset[y], marker="o", markersize=3,label=direction)
                ax.set(title=f"{model} / {condition}", xlabel="geometry radius", ylabel=ylabel)
                if y == "return_retention": ax.axhline(.9,color="gray",linestyle="--",linewidth=.7)
                if i==0 and j==0: ax.legend(fontsize=7)
        _save(fig,root,filename,files)

    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for ax,condition in zip(axes,("nominal","shifted")):
        part=summary[(summary.condition==condition)&(summary.direction=="optimized_shifted")]
        for model,group in part.groupby("model"):
            ax.plot(group.radius,group.paired_delta_return,marker="o",label=model)
        ax.set(title=condition,xlabel="geometry radius",ylabel="paired Δ return")
        ax.legend(fontsize=6)
    _save(fig,root,"frozen_vs_adapted_radius.png",files)

    fig, axes=plt.subplots(1,2,figsize=(11,4))
    for ax,condition in zip(axes,("nominal","shifted")):
        part=summary[(summary.condition==condition)&(summary.direction=="optimized_shifted")]
        for model,group in part.groupby("model"):
            ax.plot(group.delta_mse,group.paired_delta_return,marker="o",label=model)
        ax.set(title=condition,xlabel="fixed-bank Δ latent MSE",ylabel="paired Δ return")
        ax.legend(fontsize=6)
    _save(fig,root,"delta_mse_vs_delta_return.png",files)

    fig, axes=plt.subplots(2,4,figsize=(15,7),sharex=True)
    for i,condition in enumerate(("nominal","shifted")):
        for j,model in enumerate(("frozen","dynamics_only_42000001",
                                    "dynamics_only_42000002","dynamics_only_42000003")):
            ax=axes[i,j]
            part=measured[(measured.condition==condition)&(measured.model==model)&
                          (measured.direction=="optimized_shifted")]
            for seed,group in part.groupby("evaluation_seed"):
                ax.plot(group.radius,group.paired_delta_return,linewidth=.8,alpha=.7,label=str(seed))
            ax.set(title=f"{model} / {condition}",xlabel="geometry radius",ylabel="paired Δ return")
            if i==0 and j==0: ax.legend(fontsize=6)
    _save(fig,root,"per_seed_traces.png",files)
    return {path.name:file_sha256(path) for path in files}


def e2_report(root: Path, rows: list[dict]) -> dict[str, str]:
    plan=json.loads((root/"plan.json").read_text())
    frame=_frame(rows)
    coverage=[]
    for item in plan["matches"]:
        if "directions" in item:
            for direction,info in item["directions"].items():
                coverage.append(dict(model=item["model"],condition=item["condition"],
                    status=item["status"],reason=item.get("reason",""),
                    direction=direction,epsilon=item["epsilon"],
                    radius=info["radius"],calibration_delta_mse=info["achieved"],
                    calibration_error=info["error"],validation_delta_mse=info["validation_mean"],
                    validation_error=info["validation_error"],
                    validation_tolerance=info["validation_tolerance"],
                    validation_pair_error=item["validation_pair_error"],
                    validation_pair_tolerance=item["validation_pair_tolerance"],
                    calibration_bank_sha256=item["calibration_bank_sha256"],
                    validation_bank_sha256=";".join(item["validation_bank_sha256"])))
        else:
            coverage.append(dict(model=item["model"],condition=item["condition"],
                status=item["status"],reason=item.get("reason","")))
    files=[]
    path=root/"matching_coverage.csv";pd.DataFrame(coverage).to_csv(path,index=False);files.append(path)
    measured=frame[frame.direction!="baseline"]
    if len(measured):
        summary=measured.groupby(["model","condition","direction"],as_index=False).agg(
            mean_paired_delta_return=("paired_delta_return","mean"),
            sd_paired_delta_return=("paired_delta_return","std"),
            mean_control_bank_delta_mse=("fixed_bank_loss_change","mean"),
            episodes=("evaluation_seed","nunique"))
    else:
        summary=pd.DataFrame(columns=["model","condition","direction","mean_paired_delta_return",
            "sd_paired_delta_return","mean_control_bank_delta_mse","episodes"])
    path=root/"matched_summary.csv";summary.to_csv(path,index=False);files.append(path)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,condition in zip(axes,("nominal","shifted")):
        part=measured[measured.condition==condition]
        for direction,group in part.groupby("direction"):
            ax.scatter(group.fixed_bank_loss_change,group.paired_delta_return,
                       label=direction,s=18,alpha=.7)
        ax.set(title=condition,xlabel="control-bank Δ latent MSE",ylabel="paired Δ return")
        if len(part): ax.legend(fontsize=7)
    _save(fig,root,"matched_mse_vs_return.png",files)
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,condition in zip(axes,("nominal","shifted")):
        part=summary[summary.condition==condition]
        for direction,group in part.groupby("direction"):
            ax.scatter(group.model,group.mean_paired_delta_return,label=direction)
        ax.set(title=condition,xlabel="checkpoint",ylabel="mean paired Δ return")
        ax.tick_params(axis="x",labelrotation=30,labelsize=7)
        if len(part): ax.legend(fontsize=7)
    _save(fig,root,"matched_paired_return.png",files)
    return {path.name:file_sha256(path) for path in files}

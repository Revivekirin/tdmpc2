#!/usr/bin/env python3
"""P1-A: exact first-step Adam-moment vectors and saved milestone state gaps."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-p1", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("Output directory must be new")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from research.dynamics_shift.checkpoints import file_sha256
    from research.dynamics_shift.fixed_replay_trajectory import (MILESTONES, RADII,
        first_adam_gradient_from_state, load_predictor_snapshot, load_reference_trajectory,
        predictor_vector, vector_cosine)
    reference, tape, updates, milestones = load_reference_trajectory(args.reference_p1)
    arms = ("adam",) + tuple(f"sam_{r:g}" for r in RADII)
    starts = {arm: load_predictor_snapshot(args.reference_p1, arm, 0) for arm in arms}
    ones = {arm: load_predictor_snapshot(args.reference_p1, arm, 1) for arm in arms}
    start = predictor_vector(starts["adam"])
    if any(not torch.equal(predictor_vector(starts[arm]), start) or starts[arm]["optimizer"]["state"]
           for arm in arms):
        raise ValueError("Arms did not share a fresh identical predictor/Adam state")
    gradients = {arm: first_adam_gradient_from_state(ones[arm]) for arm in arms}
    deltas = {arm: predictor_vector(ones[arm]) - start for arm in arms}
    first_rows = []
    adam_g, adam_delta = gradients["adam"], deltas["adam"]
    for arm in arms:
        update = next(x for x in updates if x["arm"] == arm and int(x["step"]) == 1)
        g, delta = gradients[arm], deltas[arm]
        clip = float(update["clipped_gradient_norm"])
        if not np.isclose(float(g.norm()), clip, rtol=2e-4, atol=1e-10) or \
                not np.isclose(float(delta.norm()), float(update["update_norm"]), rtol=2e-4, atol=1e-8):
            raise ValueError(f"Step-one vector/log mismatch: {arm}")
        if not np.isclose(float(adam_g.norm()), float(update["raw_gradient_norm"]),
                          rtol=2e-4, atol=1e-10):
            raise ValueError("Common initial raw gradient norm differs")
        if arm == "adam" and not np.isclose(float(update["raw_gradient_norm"]), clip,
                                               rtol=2e-4, atol=1e-10):
            raise ValueError("Adam first step was clipped; raw vector cannot be reconstructed")
        group = ones[arm]["optimizer"]["param_groups"][0]
        start32 = start.to(torch.float32)
        g32 = g.to(torch.float32)
        predicted_after = start32 - group["lr"] * g32 / (g32.abs() + group["eps"])
        adam_formula_error = float((predicted_after.to(torch.float64) -
                                    predictor_vector(ones[arm])).abs().max())
        if adam_formula_error > 2e-6:
            raise ValueError(f"Adam first-step formula differs: {arm}")
        first_rows.append(dict(arm=arm, radius=float(update["radius"]),
            raw_gradient_norm=float(adam_g.norm()), clipped_gradient_norm=float(g.norm()),
            sam_second_gradient_norm=float(g.norm()) if arm != "adam" else None,
            sam_gradient_gap_from_adam=float((g-adam_g).norm()),
            gradient_relative_gap=float((g-adam_g).norm()/adam_g.norm()),
            sam_gradient_cosine_with_adam=vector_cosine(g,adam_g),
            displacement_norm=float(delta.norm()),
            displacement_gap_from_adam=float((delta-adam_delta).norm()),
            displacement_relative_gap=float((delta-adam_delta).norm()/adam_delta.norm()),
            displacement_cosine_with_adam=vector_cosine(delta,adam_delta),
            raw_gradient_to_displacement_cosine=vector_cosine(adam_g,delta),
            optimizer_gradient_to_displacement_cosine=vector_cosine(g,delta),
            adam_formula_max_abs_error=adam_formula_error))
    milestone_rows = []
    for step in MILESTONES:
        baseline = predictor_vector(load_predictor_snapshot(args.reference_p1, "adam", step))
        for arm in arms:
            vector = predictor_vector(load_predictor_snapshot(args.reference_p1, arm, step))
            cum = vector-start
            baseline_cum = baseline-start
            milestone_rows.append(dict(arm=arm, radius=0. if arm=="adam" else float(arm[4:]),
                step=step, parameter_gap_from_adam=float((vector-baseline).norm()),
                cumulative_displacement_norm=float(cum.norm()),
                cumulative_displacement_cosine_with_adam=vector_cosine(cum,baseline_cum)))
    by_step = {int(row["step"]): row for row in updates if row["arm"] == "adam"}
    norm_rows = []
    for row in updates:
        base = by_step[int(row["step"])]
        norm_rows.append(dict(arm=row["arm"], step=int(row["step"]),
            raw_gradient_norm=float(row["raw_gradient_norm"]),
            clipped_gradient_norm=float(row["clipped_gradient_norm"]),
            optimizer_gradient_norm=float(row["sam_second_gradient_norm"] or row["raw_gradient_norm"]),
            displacement_norm=float(row["update_norm"]),
            raw_norm_difference_from_adam=float(row["raw_gradient_norm"])-float(base["raw_gradient_norm"]),
            update_norm_difference_from_adam=float(row["update_norm"])-float(base["update_norm"]),
            update_cosine_with_own_raw_gradient=float(row["update_cosine"])))
    args.output.mkdir(parents=True)
    write_csv(args.output/"first_step_vectors.csv",first_rows)
    write_csv(args.output/"milestone_parameter_gaps.csv",milestone_rows)
    write_csv(args.output/"norm_trajectories.csv",norm_rows)
    sam = first_rows[1:]
    fig,axes=plt.subplots(2,1,figsize=(7,8))
    radii=[x["radius"] for x in sam]
    axes[0].loglog(radii,[x["sam_gradient_gap_from_adam"] for x in sam],"o-",label="SAM second gradient gap")
    axes[0].loglog(radii,[x["displacement_gap_from_adam"] for x in sam],"o-",label="Adam displacement gap")
    axes[0].set(xlabel="Raw Euclidean SAM radius",ylabel="L2 gap at first update")
    axes[0].legend();axes[0].grid(alpha=.2)
    axes[1].semilogx(radii,[1-x["sam_gradient_cosine_with_adam"] for x in sam],"o-",label="1 − gradient cosine")
    axes[1].semilogx(radii,[1-x["displacement_cosine_with_adam"] for x in sam],"o-",label="1 − displacement cosine")
    axes[1].set(xlabel="Raw Euclidean SAM radius",ylabel="Angular difference at first update")
    axes[1].legend();axes[1].grid(alpha=.2)
    fig.tight_layout();fig.savefig(args.output/"first_step_gradient_update.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for arm in arms[1:]:
        rows=[x for x in milestone_rows if x["arm"]==arm]
        ax.plot([x["step"] for x in rows],[x["parameter_gap_from_adam"] for x in rows],"o-",label=arm)
    ax.set(xlabel="Fixed-replay update",ylabel="Predictor parameter gap from Adam (L2)")
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(args.output/"milestone_parameter_gap.png",dpi=160);plt.close(fig)
    manifest = dict(status="PASS",reference_p1=str(args.reference_p1),
        reference_manifest_sha256=file_sha256(args.reference_p1/"manifest.json"),
        reference_tape_sha256=reference["tape_sha256"],
        checkpoint_sha256=reference["checkpoint_sha256"],arms=list(arms),
        scope="Exact first-step clipped gradients from fresh Adam moments and snapshot displacements; "
              "later steps provide logged norms and milestone parameter gaps, not per-step vector angles.",
        files={name:file_sha256(args.output/name) for name in
               ("first_step_vectors.csv","milestone_parameter_gaps.csv","norm_trajectories.csv",
                "first_step_gradient_update.png","milestone_parameter_gap.png")})
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()

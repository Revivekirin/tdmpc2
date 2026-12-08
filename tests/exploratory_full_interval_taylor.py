#!/usr/bin/env python3
"""Read-only H1 Taylor checks for every actual nominal→3000 predictor endpoint.

The nominal 750k model supplies theta_0.  Saved step-0 predictors must equal
it exactly; DQ-Adam's recorded initial model hash is checked against its actual
tensor hash at runtime.  The displacement aggregates many optimizer updates.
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

import exploratory_update_geometry as prior

OUTPUT = prior.RESULTS / "exploratory_full_interval_taylor_v1"
OLD_RESULTS = prior.RESULTS / "exploratory_update_geometry_v1"
KIND = "full_0_to_3000_milestone_displacement"
METHODS = prior.METHODS
FAMILIES = prior.FAMILIES
SEEDS = prior.ADAPT_SEEDS


def sha(path: Path) -> str:
    return prior.sha(path)


def source_inventory() -> tuple[list[dict], list[dict], dict]:
    snapshots, banks, _, previous = prior.audit_sources()
    finals = {(r["family"], r["method"], int(r["adaptation_seed"])): r
              for r in snapshots if r["milestone"] == 3000 and r["status"] == "PRESENT"}
    starts = {(r["family"], r["method"], int(r["adaptation_seed"])): r
              for r in snapshots if r["milestone"] == 0 and r["status"] == "PRESENT"}
    rows, initial_hashes = [], set()
    for family in FAMILIES:
        for method in METHODS:
            for seed in SEEDS:
                key = family, method, seed
                if key not in finals:
                    raise ValueError(f"Actual final predictor is missing: {key}")
                run = prior.directory(*key)
                done = json.loads((run / "completion.json").read_text())
                manifest = json.loads((run / "manifest.json").read_text())
                initial = done.get("initial_model_hash")
                if (done.get("status") != "PASS" or
                        initial != manifest.get("initial_model_hash") or not initial):
                    raise ValueError(f"Initial model provenance differs: {key}")
                initial_hashes.add(initial)
                start = starts.get(key)
                rows.append(dict(pair_index=len(rows), family=family, method=method,
                                 adaptation_seed=seed, from_transition=0,
                                 to_transition=3000, interval_transitions=3000,
                                 missing_requested_inside="", displacement_kind=KIND,
                                 from_path=str(prior.NOMINAL / "model.pt"),
                                 from_sha256=previous["nominal_model_sha256"],
                                 to_path=finals[key]["path"],
                                 to_sha256=finals[key]["snapshot_sha256"],
                                 saved_step0_path=start["path"] if start else "",
                                 saved_step0_sha256=start["snapshot_sha256"] if start else "",
                                 initial_model_tree_hash=initial,
                                 run_manifest_sha256=sha(run / "manifest.json"),
                                 selected_curvature=1))
    if len(rows) != 24 or len(initial_hashes) != 1:
        raise ValueError("Incomplete 2×4×3 final grid or unequal recorded initialization")
    info = dict(status="AUDITED", evaluation_status="NOT_RUN", pair_count=24,
                curvature_law_rows_expected=48, from_transition=0, to_transition=3000,
                displacement_kind=KIND, initial_model_tree_hash=next(iter(initial_hashes)),
                nominal_model_sha256=previous["nominal_model_sha256"],
                nominal_optimizer_sha256=previous["nominal_optimizer_sha256"],
                bank_index_sha256=previous["bank_index_sha256"],
                bank_count=len(banks), adaptation_seeds=list(SEEDS),
                evaluation_seeds=list(prior.EVAL_SEEDS),
                loss_definition=previous["loss_definition"],
                predictor_coordinates=previous["predictor_coordinates"],
                start_model="identical nominal 750k model.pt, tensor-verified at runtime",
                dq_adam_step0="No stored step-0 snapshot; recorded initial model tree hash must equal nominal model tree hash",
                source_sha256=sha(Path(__file__)),
                imported_source_sha256={**previous["imported_source_sha256"],
                    str(Path(prior.__file__).relative_to(prior.ROOT)):sha(Path(prior.__file__)),
                    "experiments/nsgym/scripts/training_support.py":
                    sha(prior.ROOT / "experiments/nsgym/scripts/training_support.py")},
                previous_experiment_sha256=(sha(OLD_RESULTS / "gradient_alignment.csv")
                    if (OLD_RESULTS / "gradient_alignment.csv").is_file() else ""),
                no_training=True, no_simulator=True, no_replay_writes=True,
                no_optimizer_construction=True, no_full_hessian=True)
    return rows, banks, info


def audit(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"New versioned output already exists: {output}")
    pairs, banks, info = source_inventory()
    output.mkdir(parents=True)
    prior.write_new_csv(output / "full_interval_inventory.csv", pairs)
    prior.write_new_csv(output / "bank_inventory.csv", banks)
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    (output / "FINDINGS.md").write_text(
        "# Full 0→3000 H1 Taylor analysis\n\nInput audit PASS; model evaluation NOT_RUN. "
        "DQ-Adam uses the verified nominal initial model because no step-0 snapshot exists.\n")
    print("PASS audit: 24 actual final snapshots, one nominal initial model, 80 fixed banks", flush=True)


def verify_initial_model(reference: dict, pairs: list[dict], expected_tree_hash: str) -> None:
    """Resolve the exact recorded initial hash and every available saved step-0 predictor."""
    import torch
    from research.dynamics_shift.checkpoint_load import resolved_model_state
    sys.path.insert(0, str(prior.ROOT / "experiments/nsgym/scripts"))
    from training_support import tree_hash

    actual = tree_hash(reference)
    if actual != expected_tree_hash:
        raise ValueError(f"Nominal tensor tree hash {actual} differs from run initial {expected_tree_hash}")
    predictor_keys = [key for key in reference if key.startswith("_dynamics.")]
    if not predictor_keys:
        raise ValueError("Nominal model has no predictor tensors")
    for pair in pairs:
        if not pair["saved_step0_path"]:
            if pair["method"] != "DQ-Adam":
                raise ValueError("Unexpected missing saved step-0 predictor")
            continue
        path = Path(pair["saved_step0_path"])
        if sha(path) != pair["saved_step0_sha256"]:
            raise ValueError(f"Saved step-0 file hash differs: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = resolved_model_state(payload, reference)
        if any(not torch.equal(state[key], reference[key]) for key in predictor_keys):
            raise ValueError(f"Saved step-0 predictor differs from nominal: {path}")


def run(output: Path, batch_size: int) -> None:
    import torch
    from research.dynamics_shift.checkpoint_load import resolved_model_state
    from research.dynamics_shift.evaluation_bank import load_trajectory

    info = json.loads((output / "manifest.json").read_text())
    if sha(Path(__file__)) != info["source_sha256"]:
        raise ValueError("Analysis source changed after audit")
    for relative, digest in info["imported_source_sha256"].items():
        if sha(prior.ROOT / relative) != digest:
            raise ValueError(f"Imported source changed after audit: {relative}")
    if (info["previous_experiment_sha256"] and
            sha(OLD_RESULTS / "gradient_alignment.csv") != info["previous_experiment_sha256"]):
        raise ValueError("Historical endpoint source changed after audit")
    pairs, banks, fresh = source_inventory()
    if (fresh["nominal_model_sha256"] != info["nominal_model_sha256"] or
            fresh["bank_index_sha256"] != info["bank_index_sha256"] or
            [r["to_sha256"] for r in pairs] !=
            [r["to_sha256"] for r in prior.read_csv(output / "full_interval_inventory.csv")]):
        raise ValueError("Checkpoint/bank inventory changed after audit")
    nominal = torch.load(prior.NOMINAL / "model.pt", map_location="cpu", weights_only=True)
    reference = resolved_model_state(nominal)
    verify_initial_model(reference, pairs, info["initial_model_tree_hash"])
    bank_data = {}
    for row in banks:
        record = dict(file=row["file"], sha256=row["sha256"],
                      seed=int(row["evaluation_seed"]),
                      condition=dict(parameter=row["family"], severity=float(row["severity"]),
                                     schedule="fixed"))
        bank_data[row["sha256"]] = load_trajectory(prior.BANKS, record)
    saved = output / "measurements"
    saved.mkdir(exist_ok=True)
    started = time.perf_counter()
    for index, pair in enumerate(pairs):
        path = saved / f"full-{index:02d}.json"
        receipt = saved / f"full-{index:02d}.sha256"
        if path.exists():
            if not receipt.is_file() or sha(path) != receipt.read_text().strip():
                raise ValueError(f"Completed measurement changed: {path}")
            data = json.loads(path.read_text())
            if data["alignment"]["to_sha256"] != pair["to_sha256"]:
                raise ValueError("Completed final checkpoint identity changed")
            print(f"SKIP PASS {index+1}/24 {pair['family']} {pair['method']} {pair['adaptation_seed']}", flush=True)
            continue
        alignment, curvature, taylor = prior.measure_pair(pair, banks, bank_data,
                                                            batch_size, reference)
        for row in [alignment, *curvature, *taylor]:
            row["displacement_kind"] = KIND
        if len(curvature) != 2 or len(taylor) != 2:
            raise ValueError("Nominal/shifted curvature pair incomplete")
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(dict(alignment=alignment, curvature=curvature,
                                        taylor=taylor), indent=2) + "\n")
        os.replace(temp, path)
        receipt.write_text(sha(path) + "\n")
        print(f"EVAL {index+1}/24 {pair['family']} {pair['method']} seed={pair['adaptation_seed']} 0→3000", flush=True)
    info["runtime_seconds"] = time.perf_counter() - started
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    aggregate(output)


def historical_check(rows: list[dict]) -> list[dict]:
    if not (OLD_RESULTS / "gradient_alignment.csv").is_file():
        return []
    old = defaultdict(list)
    for row in prior.read_csv(OLD_RESULTS / "gradient_alignment.csv"):
        old[(row["family"], row["method"], int(row["adaptation_seed"]))].append(row)
    checks = []
    for row in rows:
        key = row["family"], row["method"], int(row["adaptation_seed"])
        if not old[key]:
            continue
        points = sorted(old[key], key=lambda x:int(x["from_transition"]))
        if int(points[0]["from_transition"]) != 0 or int(points[-1]["to_transition"]) != 3000:
            raise ValueError("Historical trajectory lacks full endpoints")
        for law in ("nominal", "shifted"):
            old_delta = float(points[-1][f"{law}_loss_after"]) - float(points[0][f"{law}_loss_before"])
            current = float(row[f"measured_{law}_loss_change"])
            checks.append(dict(family=key[0], method=key[1], adaptation_seed=key[2], law=law,
                               historical_endpoint_change=old_delta, current_full_change=current,
                               absolute_difference=abs(current-old_delta)))
    return checks


def aggregate(output: Path) -> None:
    info = json.loads((output / "manifest.json").read_text())
    pairs = prior.read_csv(output / "full_interval_inventory.csv")
    alignment, curvature, taylor = [], [], []
    for index, pair in enumerate(pairs):
        path = output / "measurements" / f"full-{index:02d}.json"
        receipt = path.with_suffix(".sha256")
        if not path.is_file() or not receipt.is_file() or sha(path) != receipt.read_text().strip():
            raise ValueError(f"Missing or altered full displacement measurement: {path}")
        data = json.loads(path.read_text())
        if (data["alignment"]["to_sha256"] != pair["to_sha256"] or
                data["alignment"]["from_sha256"] != pair["from_sha256"]):
            raise ValueError("Full interval provenance differs")
        alignment.append(data["alignment"])
        curvature.extend(data["curvature"])
        taylor.extend(data["taylor"])
    if len(alignment) != 24 or len(curvature) != 48 or len(taylor) != 48:
        raise ValueError("Incomplete full 2×4×3×2 evaluation")
    summaries = method_summary(taylor)
    history = historical_check(alignment)
    if history and (len(history) != 36 or max(r["absolute_difference"] for r in history) > 2e-7):
        raise ValueError("Full interval endpoints disagree with previous verified losses")
    outputs = dict(gradient_alignment=alignment, directional_curvature=curvature,
                   taylor_validation=taylor, method_summary=summaries)
    if history:
        outputs["historical_endpoint_check"] = history
    for stem, rows in outputs.items():
        path = output / f"{stem}.csv"
        if path.exists():
            if path.read_text() != prior.csv_bytes(rows):
                raise ValueError(f"Existing {stem} differs from verified measurements")
        else:
            prior.write_new_csv(path, rows)
    render(output, taylor, summaries)
    info.update(status="PASS" if all(r["hvp_check"] == "PASS" for r in curvature) else "PARTIAL",
                evaluation_status="PASS", measured_pairs=len(alignment), curvature_rows=len(curvature),
                hvp_pass=sum(r["hvp_check"] == "PASS" for r in curvature),
                hvp_fd_relative_error_max=max(float(r["hvp_fd_relative_error"]) for r in curvature),
                historical_endpoint_checks=len(history),
                historical_endpoint_max_abs_difference=(max(r["absolute_difference"] for r in history)
                                                        if history else None),
                no_parameter_updates_verified=True, figures_png=4,
                output_sha256={stem:sha(output / f"{stem}.csv") for stem in outputs})
    (output / "FINDINGS.md").write_text(findings(taylor, summaries, info))
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{info['status']} full intervals={len(alignment)}/24 laws={len(taylor)}/48 "
          f"HVP={info['hvp_pass']}/48 historical_checks={len(history)}", flush=True)


def method_summary(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["family"], row["method"], row["law"])].append(row)
    summaries = []
    for (family, method, law), group in sorted(grouped.items()):
        if len(group) != 3 or {int(r["adaptation_seed"]) for r in group} != set(SEEDS):
            raise ValueError("Three-seed method comparison incomplete")
        values = lambda key:[float(r[key]) for r in group]
        first = [abs(float(r["first_order_residual"])) for r in group]
        second = [abs(float(r["taylor_residual"])) for r in group]
        summaries.append(dict(family=family, method=method, law=law, seed_count=3,
            mean_first_order_term=statistics.fmean(values("first_order_term")),
            mean_second_order_term=statistics.fmean(values("second_order_term")),
            mean_measured_change=statistics.fmean(values("measured_loss_change")),
            sd_measured_change=statistics.stdev(values("measured_loss_change")),
            mean_abs_first_order_residual=statistics.fmean(first),
            mean_abs_taylor_residual=statistics.fmean(second),
            max_abs_taylor_residual=max(second),
            taylor_improved_seeds=sum(b < a for a,b in zip(first,second)),
            first_order_sign_agreement=sum((float(r["first_order_term"])>0)==
                                           (float(r["measured_loss_change"])>0) for r in group),
            taylor_sign_agreement=sum((float(r["taylor_prediction"])>0)==
                                      (float(r["measured_loss_change"])>0) for r in group)))
    return summaries


def render(output: Path, rows: list[dict], summaries: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    markers = {"D-Adam":"o", "D-SAM":"s", "DQ-Adam":"^", "DQ-SAM":"D"}
    colors = {42000001:"#1f77b4", 42000002:"#ff7f0e", 42000003:"#2ca02c"}
    def scatter(law, field, stem):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for family, ax in zip(FAMILIES, axes):
            subset = [r for r in rows if r["law"] == law and r["family"] == family]
            x = [float(r[field]) for r in subset]
            y = [float(r["measured_loss_change"]) for r in subset]
            for r, xv, yv in zip(subset,x,y):
                ax.scatter(xv,yv,marker=markers[r["method"]],
                           color=colors[int(r["adaptation_seed"])],s=75,alpha=.85)
            low, high = min(x+y), max(x+y)
            pad = max((high-low)*.06,1e-7)
            ax.plot([low-pad,high+pad],[low-pad,high+pad],color="black",
                    linewidth=.8,linestyle="--",label="y=x")
            ax.set(xlim=(low-pad,high+pad),ylim=(low-pad,high+pad),
                   xlabel=field.replace("_"," "),ylabel="Measured C",title=family)
            ax.set_aspect("equal",adjustable="box")
        method_handles=[Line2D([0],[0],marker=markers[m],color="black",linestyle="None",label=m)
                        for m in METHODS]
        seed_handles=[Line2D([0],[0],marker="o",color=colors[s],linestyle="None",label=str(s))
                      for s in SEEDS]
        fig.legend(handles=method_handles+seed_handles,loc="lower center",ncol=7,fontsize=8)
        fig.suptitle(f"{law} H1 | full 0→3000 displacement | {field.replace('_',' ')} vs C")
        fig.tight_layout(rect=(0,.07,1,.94))
        for suffix in ("png","pdf"):
            path=figures/f"{stem}.{suffix}"
            if not path.exists():fig.savefig(path,dpi=180)
        plt.close(fig)
    scatter("nominal","taylor_prediction","01_nominal_second_order")
    scatter("shifted","taylor_prediction","02_shifted_second_order")
    fig,axes=plt.subplots(2,2,figsize=(12,10))
    for i,law in enumerate(("nominal","shifted")):
        for j,family in enumerate(FAMILIES):
            ax=axes[i,j]
            subset=[r for r in rows if r["law"]==law and r["family"]==family]
            x=[float(r["first_order_term"]) for r in subset]
            y=[float(r["measured_loss_change"]) for r in subset]
            for r,xv,yv in zip(subset,x,y):
                ax.scatter(xv,yv,marker=markers[r["method"]],
                           color=colors[int(r["adaptation_seed"])],s=65)
            low,high=min(x+y),max(x+y);pad=max((high-low)*.06,1e-7)
            ax.plot([low-pad,high+pad],[low-pad,high+pad],"k--",linewidth=.8)
            ax.set(xlabel="First-order A",ylabel="Measured C",title=f"{family} {law}")
    fig.suptitle("First-order prediction versus actual full-interval H1 loss change")
    method_handles=[Line2D([0],[0],marker=markers[m],color="black",linestyle="None",label=m)
                    for m in METHODS]
    seed_handles=[Line2D([0],[0],marker="o",color=colors[s],linestyle="None",label=str(s))
                  for s in SEEDS]
    fig.legend(handles=method_handles+seed_handles,loc="lower center",ncol=7,fontsize=8)
    fig.tight_layout(rect=(0,.07,1,.96))
    for suffix in ("png","pdf"):
        path=figures/f"03_first_order.{suffix}"
        if not path.exists():fig.savefig(path,dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for i,law in enumerate(("nominal","shifted")):
        for j,family in enumerate(FAMILIES):
            ax=axes[i,j]
            subset=[r for r in summaries if r["law"]==law and r["family"]==family]
            positions=list(range(len(METHODS)))
            for k,method in enumerate(METHODS):
                row=next(r for r in subset if r["method"]==method)
                ax.plot([k-.18,k+.18],[float(row["mean_abs_first_order_residual"])]*2,
                        color="gray",linewidth=3)
                ax.plot([k-.18,k+.18],[float(row["mean_abs_taylor_residual"])]*2,
                        color="black",linewidth=3)
                for seed in SEEDS:
                    item=next(r for r in rows if r["law"]==law and r["family"]==family and
                              r["method"]==method and int(r["adaptation_seed"])==seed)
                    ax.scatter(k,abs(float(item["taylor_residual"])),marker=markers[method],
                               color=colors[seed],s=55,zorder=3)
            ax.set(xticks=positions,xticklabels=METHODS,ylabel="Absolute residual",
                   title=f"{family} {law}")
    fig.suptitle("Full-interval Taylor residuals: gray A-only mean, black A+B mean, colored seeds")
    fig.tight_layout()
    for suffix in ("png","pdf"):
        path=figures/f"04_method_residuals.{suffix}"
        if not path.exists():fig.savefig(path,dpi=180)
    plt.close(fig)


def findings(rows: list[dict], summaries: list[dict], info: dict) -> str:
    lines=["# Full 0→3000 predictor displacement: H1 Taylor validation", "",
           f"**{info['status']}**: 24 actual final predictors, 48 nominal/shifted law rows, "
           f"HVP checks {info['hvp_pass']}/48. This is an aggregate of optimizer updates.", "",
           "The common start is the tensor-verified nominal 750k predictor. DQ-Adam has "
           "no saved step-0 snapshot; its recorded initial model tensor hash equals the "
           "nominal checkpoint and all other runs' initial hash.", "",
           "| Family | Method | Law | mean A | mean B | mean C | mean abs(C−A) | mean abs(C−A−B) | improved seeds |", 
           "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f"| {r['family']} | {r['method']} | {r['law']} | "
                     f"{r['mean_first_order_term']:.6g} | {r['mean_second_order_term']:.6g} | "
                     f"{r['mean_measured_change']:.6g} | {r['mean_abs_first_order_residual']:.6g} | "
                     f"{r['mean_abs_taylor_residual']:.6g} | {r['taylor_improved_seeds']}/3 |")
    lines += ["",f"HVP finite-difference maximum relative error: {info['hvp_fd_relative_error_max']:.4g}. "
             f"Previous final-loss endpoint checks: {info['historical_endpoint_checks']}; "
             f"maximum difference {info['historical_endpoint_max_abs_difference']}.", "",
             "The Hessian is evaluated only at theta_0. A small Taylor residual for these "
             "endpoints does not establish constant curvature along the trajectory. "
             "The displacement is not an optimizer step, and H1 fixed-bank prediction "
             "does not establish closed-loop control robustness.", ""]
    return "\n".join(lines)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("audit","run","aggregate"))
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--batch-size",type=int,default=256)
    args=parser.parse_args()
    if args.phase=="audit":audit(args.output)
    elif args.phase=="run":
        if args.batch_size<1:raise ValueError("Batch size must be positive")
        run(args.output,args.batch_size)
    else:aggregate(args.output)


if __name__=="__main__":main()

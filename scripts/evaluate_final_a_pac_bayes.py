"""Compute Final-A Gaussian-prior feasibility from completed P3 checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from research.dynamics_shift import pac_bayes_feasibility as core  # noqa: E402


COLORS = {"D1": "#177e9c", "DH": "#4e9a56", "DQ1": "#c48825", "DQH": "#915baa"}
METHODS = core.METHODS


def figure(path, source, rows, draw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12, 6.75))
    draw(fig)
    fig.savefig(path.with_suffix(".svg"), bbox_inches=None)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches=None)
    plt.close(fig)
    core.write_csv(path.with_name(path.name + "-source.csv"), rows)
    return dict(name=path.name,svg=str(path.with_suffix(".svg")),
                pdf=str(path.with_suffix(".pdf")),source_csv=str(path.with_name(path.name+"-source.csv")))


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", weight="bold", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.16)
    ax.spines[["top", "right"]].set_visible(False)


def method_style(method):
    stem, optimizer = method.split("-")
    return COLORS[stem], "--" if optimizer == "SAM" else "-"


def analysis_provenance(optimizer_log=None):
    paths=(ROOT/"scripts/evaluate_final_a_pac_bayes.py",
           ROOT/"tdmpc2/research/dynamics_shift/pac_bayes_feasibility.py")
    return dict(source_code_sha256={str(path.relative_to(ROOT)):core.file_sha(path) for path in paths},
                optimizer_log_sha256=core.file_sha(optimizer_log) if optimizer_log else None,
                local_git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())


def figures(out, inputs, curves, best, summary):
    import matplotlib.pyplot as plt
    import numpy as np

    directory=out/"figures"
    register=[]
    def displacement_draw(fig):
        ax=fig.add_subplot(111)
        groups=[[r["displacement_l2"] for r in inputs if r["method"]==m] for m in METHODS]
        artists=ax.boxplot(groups,patch_artist=True,showfliers=False,medianprops={"color":"#172532"})
        for patch,m in zip(artists["boxes"],METHODS):
            patch.set_facecolor(method_style(m)[0]);patch.set_alpha(0.65)
        ax.set_xticks(range(1,9),METHODS,rotation=25,ha="right")
        style(ax,"Dynamics predictor displacement · 30 checkpoints per method","Method","||θ − θ₀||₂")
        fig.tight_layout()
    register.append(figure(directory/"F01_adaptation_displacement",inputs,inputs,displacement_draw))

    # Median curves retain each method's 30-condition/seed population; n is fixed for the KL plot.
    kl_rows=[];trade_rows=[]
    grouped=defaultdict(list)
    for r in curves:
        if r["radius"]==1e-2 and r["hypothetical_iid_n"]==1000:
            grouped[(r["method"],r["posterior_sigma"])].append(r)
    for (method,sigma),items in grouped.items():
        kl_rows.append(dict(method=method,posterior_sigma=sigma,checkpoint_count=len(items),
                            median_kl=median(r["kl"] for r in items),
                            radius=1e-2,hypothetical_iid_n=1000))
    # For p≈794k the χ² transition occupies <1% in σ. Resolve it from stored
    # displacements analytically; a 0.05-dex grid aliases the trade-off curve.
    from scipy.stats import chi2
    p=int(inputs[0]["dynamics_dimension"])
    center=0.01/math.sqrt(p)
    for method in METHODS:
        distances=[r["displacement_l2"] for r in inputs if r["method"]==method]
        for index in range(401):
            sigma=center*(0.98+index*0.04/400)
            tail=float(chi2.sf((0.01/sigma)**2,p))
            if not 1e-8 < tail < 1-1e-8:
                continue
            kl=median(d*d/(2*sigma*sigma) for d in distances)
            comp=core.complexity(kl,1000)
            trade_rows.append(dict(method=method,posterior_sigma=sigma,checkpoint_count=len(distances),
                                   median_kl=kl,median_complexity=comp,tail_probability=tail,
                                   radius=0.01,hypothetical_iid_n=1000,
                                   grid_type="chi_square_transition_zoom"))
    def kl_draw(fig):
        ax=fig.add_subplot(111)
        for m in METHODS:
            items=sorted((r for r in kl_rows if r["method"]==m),key=lambda r:r["posterior_sigma"])
            color,line=method_style(m)
            ax.plot([r["posterior_sigma"] for r in items],[r["median_kl"] for r in items],line,color=color,label=m,lw=1.8)
        ax.set_xscale("log");ax.set_yscale("log")
        style(ax,"Gaussian-prior KL versus σ · median of 30 checkpoints/method","Posterior and prior σ","KL")
        ax.legend(ncol=4,fontsize=8,frameon=False)
        fig.tight_layout()
    register.append(figure(directory/"F02_kl_vs_sigma",kl_rows,kl_rows,kl_draw))

    def trade_draw(fig):
        ax=fig.add_subplot(111)
        for m in METHODS:
            items=sorted((r for r in trade_rows if r["method"]==m),key=lambda r:r["posterior_sigma"])
            color,line=method_style(m)
            ax.plot([r["tail_probability"] for r in items],
                    [r["median_complexity"] for r in items],line,color=color,label=m,lw=1.8)
        ax.set_xlim(0,1);ax.set_yscale("log")
        style(ax,"Complexity–tail trade-off · χ² transition zoom, ρ=0.01, hypothetical n=1000","χ² tail probability","Median normalized complexity")
        ax.text(0.50,0.52,"χ² transition resolved from stored displacements; complexity remains far above 1",
                transform=ax.transAxes,fontsize=9,ha="center")
        ax.legend(ncol=4,fontsize=8,frameon=False)
        fig.tight_layout()
    register.append(figure(directory/"F03_complexity_tail",trade_rows,trade_rows,trade_draw))

    def heat_draw(fig):
        axes=fig.subplots(1,3,sharey=True)
        for ax,n in zip(axes,core.N_VALUES):
            items=[r for r in summary if r["hypothetical_iid_n"]==n]
            matrix=np.array([[next(r["median_min_penalty"] for r in items if r["method"]==m and r["radius"]==rho)
                              for rho in core.RADII] for m in METHODS])
            ax.imshow(matrix,cmap="Blues",aspect="auto",vmin=1,vmax=1.18)
            ax.set_xticks(range(3),[f"{rho:g}" for rho in core.RADII]);ax.set_yticks(range(8),METHODS,fontsize=8)
            ax.set_title(f"hypothetical n={n}")
            ax.set_xlabel("Radius ρ")
            for i in range(8):
                for j in range(3):
                    ax.text(j,i,f"{matrix[i,j]:.3f}",ha="center",va="center",fontsize=8,
                            color="white" if matrix[i,j] > 1.1 else "#173047")
        fig.suptitle("Minimum complexity + tail · median over 30 checkpoints/method",weight="bold")
        fig.text(0.5,0.055,"All cells >1; n is hypothetical i.i.d. sensitivity",ha="center",fontsize=9)
        fig.subplots_adjust(left=0.15,right=0.98,top=0.83,bottom=0.16,wspace=0.13)
    register.append(figure(directory/"F04_min_penalty",summary,summary,heat_draw))

    n_rows=[r for r in summary if r["radius"]==1e-2]
    def n_draw(fig):
        ax=fig.add_subplot(111)
        for m in METHODS:
            items=sorted((r for r in n_rows if r["method"]==m),key=lambda r:r["hypothetical_iid_n"])
            color,line=method_style(m)
            ax.plot([r["hypothetical_iid_n"] for r in items],[r["median_min_penalty"] for r in items],
                    line,color=color,marker="o",label=m)
        ax.axhline(1,color="#666666",lw=1,ls=":",label="vacuity gate")
        ax.set_xscale("log");ax.set_yscale("log")
        style(ax,"Sample-size sensitivity · ρ=0.01; hypothetical i.i.d. n","Hypothetical independent sample size n","Minimum penalty, method median")
        ax.legend(ncol=3,fontsize=8,frameon=False)
        fig.tight_layout()
    register.append(figure(directory/"F05_sample_size_sensitivity",n_rows,n_rows,n_draw))

    paired=[]
    for condition in sorted({r["training_condition"] for r in inputs}):
        for stem in COLORS:
            for optimizer in ("Adam","SAM"):
                method=f"{stem}-{optimizer}"
                items=[r for r in inputs if r["training_condition"]==condition and r["method"]==method]
                assert len(items)==3
                paired.append(dict(training_condition=condition,method=method,seed_count=3,
                                   mean_displacement=mean(r["displacement_l2"] for r in items),
                                   median_displacement=median(r["displacement_l2"] for r in items)))
    def condition_draw(fig):
        axes=fig.subplots(1,2,sharey=True)
        for ax,(family,label) in zip(axes,(("torso_mass","Mass"),("bthigh_damping","Damping"))):
            conditions=sorted((c for c in {r["training_condition"] for r in paired} if c.startswith(family)),
                              key=lambda c:float(c.split("-k")[-1]))
            for m in METHODS:
                vals=[next(r["mean_displacement"] for r in paired if r["training_condition"]==c and r["method"]==m)
                      for c in conditions]
                color,line=method_style(m)
                ax.plot(range(5),vals,line,color=color,marker="o",label=m,lw=1.7)
            ax.set_xticks(range(5),[c.split("-k")[-1] for c in conditions])
            style(ax,label+" · all 5 shifts","Physical ratio","Mean displacement, n=3 seeds")
        axes[1].legend(ncol=2,fontsize=8,frameon=False)
        fig.tight_layout()
    register.append(figure(directory/"F06_condition_adam_sam",paired,paired,condition_draw))
    return register


def findings(out,inputs,best,summary,gate,delta):
    n_groups=[]
    for n in core.N_VALUES:
        items=[r for r in best if r["hypothetical_iid_n"]==n]
        n_groups.append((n,sum(r["pinsker_gate_nonvacuous"] for r in items),len(items)))
    all_vacuous=all(count==0 for _,count,_ in n_groups)
    globally_certified=sum(r["all_sigma_vacuous_certified"] for r in gate)
    boundary_count=sum(r["sigma_at_grid_boundary"] for r in best)
    lines=["# Final-A · Gaussian-prior PAC-Bayes feasibility", "",
           f"Measured dynamics checkpoints: {len(inputs)}; parameter dimension: {inputs[0]['dynamics_dimension']}; delta={delta}.",
           "Exact displacement uses stored predictor tensors and nominal parent. Each method has 30 final E2 checkpoints across all 10 shifts and three seeds.",
           "", "## Feasibility gate", "",
           "The table counts radius × checkpoint settings after selecting the minimum over the stated σ grid. n is hypothetical i.i.d. sample-size sensitivity.",
           "", "| Hypothetical n | Nonvacuous / 720 settings |", "|---:|---:|"]
    lines.extend(f"| {n} | {count}/{total} |" for n,count,total in n_groups)
    lines += ["", "A setting with normalized complexity + χ² tail ≥1 is vacuous for this Pinsker-style gate.",
              f"All {boundary_count}/{len(best)} grid minima are at the σ boundary, so the grid alone does not establish the global minimum.",
              f"A separate χ²-quantile split certifies penalty ≥1 for every σ>0 in {globally_certified}/{len(gate)} radius × checkpoint × hypothetical-n settings.",
              "The Gaussian prior/posterior construction and σ grid are descriptive; choosing σ on the same data requires hyperparameter-selection correction.",
              "Online transitions are correlated and are not being asserted to supply an i.i.d. n=10000.",
              "No bounded prediction loss or posterior empirical risk has been established; therefore no certified population-risk bound is claimed."]
    if all_vacuous and globally_certified==len(gate):
        lines += ["", "**Decision:** The tested equal-variance Gaussian-prior normalized-Pinsker construction is vacuous for all σ>0, listed radii and hypothetical n. Stop this bound route for the paper; retain as a limitation. This does not rule out all PAC-Bayes formulations."]
    elif all_vacuous:
        lines += ["", "**Decision:** Every tested grid point is vacuous; the global-σ gate is unresolved for some settings. Report only the grid result."]
    else:
        lines += ["", "**Decision:** Some settings pass the numerical gate. They require a bounded-loss definition, independence analysis, posterior empirical risk, and σ-selection correction before any certified bound claim. No posterior sampling is performed in Final-A."]
    (out/"theoretical_findings.md").write_text("\n".join(lines)+"\n")
    (out/"limitations.md").write_text(
        "# Limitations\n\n- Prior and posterior are isotropic Gaussians with equal σ; the prior center is the nominal pretrained dynamics predictor.\n"
        "- n=100, 1000, 10000 are hypothetical i.i.d. sensitivities. P3 online transitions are not independent samples.\n"
        "- σ is swept post hoc on a fixed grid. No hyperparameter-selection correction is included.\n"
        "- The Gaussian χ² tail is computed with scipy.stats.chi2.sf. This is a parameter-ball tail, not physical-shift transfer.\n"
        "- Bounded-loss scaling, posterior empirical prediction risk and valid population sampling assumptions are not yet defined. S0/S1 finite-search estimates are not certified suprema.\n"
        "- A vacuous normalized-Pinsker gate is evidence against this specific construction, not every possible PAC-Bayes bound. Binary-kl inversion is withheld because the required bounded empirical loss is undefined.\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","verify","render"))
    parser.add_argument("--p3-root",type=Path,required=True)
    parser.add_argument("--reuse-root",type=Path,required=True)
    parser.add_argument("--nominal-checkpoint",type=Path,required=True)
    parser.add_argument("--optimizer-log",type=Path)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--sigma-log10-min",type=float,default=-10)
    parser.add_argument("--sigma-log10-max",type=float,default=3)
    parser.add_argument("--sigma-count",type=int,default=261)
    args=parser.parse_args()
    selected,queue,nominal_sha=core.snapshot_tasks(args.p3_root,args.reuse_root,args.nominal_checkpoint)
    sigmas=core.sigma_grid(args.sigma_log10_min,args.sigma_log10_max,args.sigma_count)
    if args.action=="plan":
        print(json.dumps(dict(checkpoints=len(selected),conditions=10,methods=8,seeds=3,
                              sigma_points=len(sigmas),feasibility_rows=len(selected)*3*3*len(sigmas),
                              nominal_sha256=nominal_sha),indent=2))
        return
    out=args.output_dir.resolve()
    if args.action=="render":
        inputs=core.read_csv(out/"pac_bayes_inputs.csv")
        for row in inputs:
            row["displacement_l2"]=float(row["displacement_l2"])
            row["dynamics_dimension"]=int(row["dynamics_dimension"])
        curves=core.read_csv(out/"pac_bayes_feasibility.csv")
        for row in curves:
            for key in ("radius","posterior_sigma","kl","normalized_complexity","tail_probability"):
                row[key]=float(row[key])
            row["hypothetical_iid_n"]=int(row["hypothetical_iid_n"])
        summary=core.read_csv(out/"pac_bayes_method_summary.csv")
        for row in summary:
            for key in ("radius","median_min_penalty"):
                row[key]=float(row[key])
            row["hypothetical_iid_n"]=int(row["hypothetical_iid_n"])
        register=figures(out,inputs,curves,[],summary)
        core.write_csv(out/"figure_register.csv",register)
        manifest=json.loads((out/"manifest.json").read_text())
        manifest.update(analysis_provenance(args.optimizer_log))
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
        print(json.dumps(dict(figure_count=len(register),output_dir=str(out)),indent=2))
        return
    if args.action=="verify":
        inputs=core.read_csv(out/"pac_bayes_inputs.csv")
        for row in inputs:
            row["displacement_l2"]=float(row["displacement_l2"])
            row["dynamics_dimension"]=int(row["dynamics_dimension"])
        best=core.read_csv(out/"pac_bayes_best_settings.csv")
        for row in best:
            row["hypothetical_iid_n"]=int(row["hypothetical_iid_n"])
            row["pinsker_gate_nonvacuous"]=row["pinsker_gate_nonvacuous"]=="True"
            row["sigma_at_grid_boundary"]=row["sigma_at_grid_boundary"]=="True"
        summary=core.read_csv(out/"pac_bayes_method_summary.csv")
        gate=core.global_sigma_gate(inputs)
        core.write_csv(out/"pac_bayes_global_sigma_gate.csv",gate)
        findings(out,inputs,best,summary,gate,core.DELTA)
        manifest=json.loads((out/"manifest.json").read_text())
        manifest["global_sigma_certified_count"]=sum(r["all_sigma_vacuous_certified"] for r in gate)
        manifest["global_sigma_gate_count"]=len(gate)
        manifest.update(analysis_provenance(args.optimizer_log))
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
        print(json.dumps(dict(global_sigma_certified_count=manifest["global_sigma_certified_count"],
                              global_sigma_gate_count=len(gate)),indent=2))
        return
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Use a new, empty output directory: {out}")
    out.mkdir(parents=True)
    inputs=core.checkpoint_inputs(selected,args.nominal_checkpoint,args.optimizer_log,nominal_sha)
    core.write_csv(out/"pac_bayes_inputs.csv",inputs)
    curves,best=core.sweep(inputs,sigmas)
    summary=core.summarize(inputs,best)
    core.write_csv(out/"pac_bayes_feasibility.csv",curves)
    core.write_csv(out/"pac_bayes_best_settings.csv",best)
    core.write_csv(out/"pac_bayes_method_summary.csv",summary)
    gate=core.global_sigma_gate(inputs)
    core.write_csv(out/"pac_bayes_global_sigma_gate.csv",gate)
    register=figures(out,inputs,curves,best,summary)
    core.write_csv(out/"figure_register.csv",register)
    findings(out,inputs,best,summary,gate,core.DELTA)
    manifest=dict(status="PASS",checkpoint_count=len(inputs),condition_count=10,method_count=8,
                  adaptation_seed_count=3,nominal_model_sha256=nominal_sha,p3_revision=queue["revision"],
                  sigma_grid=dict(log10_min=args.sigma_log10_min,log10_max=args.sigma_log10_max,count=len(sigmas)),
                  radii=list(core.RADII),delta=core.DELTA,hypothetical_iid_n=list(core.N_VALUES),
                  figure_count=len(register),feasibility_rows=len(curves),
                  checkpoint_log_discrepancy_max=max(r["log_discrepancy_l2"] for r in inputs))
    manifest["global_sigma_certified_count"]=sum(r["all_sigma_vacuous_certified"] for r in gate)
    manifest["global_sigma_gate_count"]=len(gate)
    manifest.update(analysis_provenance(args.optimizer_log))
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()

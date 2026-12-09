"""Paper-ready terminal-Q figures with source rows and restrained method comparisons."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean

from .final_b_evaluation import read_csv, write_csv

METHODS=("Frozen","D1-Adam","DH-Adam","DQ1-Adam","DQH-Adam")
COLORS={"Frozen":"#777b83","D1-Adam":"#177e9c","DH-Adam":"#4e9a56",
        "DQ1-Adam":"#c48825","DQH-Adam":"#915baa"}


def _figure(root,name,source,draw,caption):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder=Path(root)/"figures";folder.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(12,6.75))
    draw(fig)
    fig.tight_layout()
    for suffix in ("svg","pdf"):fig.savefig(folder/f"{name}.{suffix}")
    plt.close(fig)
    write_csv(folder/f"{name}-source.csv",source)
    return dict(figure=name,svg=str(folder/f"{name}.svg"),pdf=str(folder/f"{name}.pdf"),
                source_csv=str(folder/f"{name}-source.csv"),caption=caption)


def _mean_by(rows,keys,fields):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    result=[]
    for key,items in groups.items():
        result.append(dict(zip(keys,key),sample_count=len(items),
                           **{field:mean(float(r[field]) for r in items) for field in fields}))
    return result


def _pearson(xs,ys):
    mx,my=mean(xs),mean(ys)
    numerator=sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    denominator=(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))**.5
    return numerator/denominator if denominator>0 else None


def render(output):
    root=Path(output)
    raw=read_csv(root/"signed_error_decomposition.csv")
    integrated=read_csv(root/"integrated_prediction_q_control.csv")
    if not raw or not integrated:return []
    register=[]
    conditions=sorted({r["condition"] for r in raw})
    labels=[c.replace("bthigh_damping-k","d ").replace("torso_mass-k","m ") for c in conditions]
    per_run=_mean_by(raw,("run_id","method","condition","adaptation_seed"),
                     ("q_imagined","q_reference","a_dynamics_induced","b_intrinsic_critic",
                      "c_total_terminal_q","a_squared","b_squared","interaction_2ab"))
    per_method_condition=_mean_by(per_run,("method","condition"),
                                  ("q_imagined","q_reference","a_dynamics_induced",
                                   "b_intrinsic_critic","c_total_terminal_q","a_squared",
                                   "b_squared","interaction_2ab"))
    def f1(fig):
        axes=fig.subplots(1,2,sharex=True,sharey=True)
        for ax,family in zip(axes,("bthigh_damping","torso_mass")):
            subset=[r for r in per_method_condition if r["condition"].startswith(family)]
            values=[float(r[field]) for r in subset for field in ("q_imagined","q_reference")]
            lo,hi=min(values),max(values)
            ax.plot([lo,hi],[lo,hi],color="#777b83",linestyle=":",linewidth=1)
            for method in METHODS:
                items=[r for r in subset if r["method"]==method]
                ax.scatter([r["q_reference"] for r in items],[r["q_imagined"] for r in items],
                           color=COLORS[method],label=method,s=32)
            ax.set_title(family.replace("_"," "))
            ax.set_xlabel("Observed finite-horizon continuation return")
            ax.grid(alpha=.2)
        axes[0].set_ylabel("Imagined-latent online Q")
        axes[1].legend(frameon=False,ncol=2,fontsize=8)
        fig.suptitle("F1 · Model terminal Q versus matched simulator continuation",weight="bold")
    register.append(_figure(root,"F1_imagined_q_reference",per_method_condition,f1,
        "Each point is a condition × method mean after bank windows and adaptation seeds. Dashed identity line; continuation follows recorded Frozen MPC."))

    def f2(fig):
        # Absolute intrinsic critic error is averaged per checkpoint, then seed.
        by_condition=_mean_by(integrated,("method","condition"),("b_mae",))
        ax=fig.add_subplot(111)
        for method in METHODS:
            lookup={r["condition"]:r for r in by_condition if r["method"]==method}
            ax.plot(range(len(conditions)),[lookup[c]["b_mae"] for c in conditions],
                    label=method,color=COLORS[method],marker="o",markersize=4,
                    linestyle=":" if method=="Frozen" else "-")
        ax.set_xticks(range(len(conditions)),labels,rotation=35,ha="right")
        ax.set_ylabel("|Q(true latent, a_H) − realized continuation| mean")
        ax.grid(alpha=.2);ax.legend(frameon=False,ncol=3)
        fig.suptitle("F2 · Intrinsic critic error by physical condition",weight="bold")
    register.append(_figure(root,"F2_true_latent_critic_error",integrated,f2,
        "Mean absolute B error per checkpoint, then across three adaptation seeds; Frozen is one checkpoint."))

    signed=_mean_by(per_run,("method",),("a_dynamics_induced","b_intrinsic_critic","c_total_terminal_q"))
    def f3(fig):
        ax=fig.add_subplot(111)
        width=.36
        for i,field in enumerate(("a_dynamics_induced","b_intrinsic_critic")):
            ax.bar([j+(i-.5)*width for j in range(5)],
                   [next(r[field] for r in signed if r["method"]==m) for m in METHODS],
                   width,label="A · dynamics-induced" if i==0 else "B · intrinsic critic",
                   color="#177e9c" if i==0 else "#c48825")
        ax.axhline(0,color="black",lw=.8)
        ax.set_xticks(range(5),METHODS);ax.set_ylabel("Mean signed terminal-Q error")
        ax.legend(frameon=False);ax.grid(axis="y",alpha=.2)
        fig.suptitle("F3 · Signed terminal-Q decomposition: C = A + B",weight="bold")
    register.append(_figure(root,"F3_signed_decomposition",per_run,f3,
        "Signed A and B are averaged over common bank windows, then adaptation seeds and conditions. Error cancellation can make C smaller than either component."))

    def f4(fig):
        import numpy as np
        ax=fig.add_subplot(111)
        lookup={(r["method"],r["condition"]):r["interaction_2ab"] for r in per_method_condition}
        matrix=np.array([[lookup[(method,c)] for c in conditions] for method in METHODS])
        scale=max(abs(float(matrix.min())),abs(float(matrix.max())),1e-9)
        image=ax.imshow(matrix,cmap="RdBu_r",vmin=-scale,vmax=scale,aspect="auto")
        ax.set_yticks(range(5),METHODS);ax.set_xticks(range(len(conditions)),labels,rotation=35,ha="right")
        fig.colorbar(image,ax=ax,label="Mean 2AB")
        fig.suptitle("F4 · Terminal-Q error interaction across 10 shifts",weight="bold")
    register.append(_figure(root,"F4_error_cancellation_2ab",per_method_condition,f4,
        "Negative 2AB denotes squared-error cancellation, positive 2AB denotes amplification. Condition means retain all adaptation seeds."))

    # Mean C² must be computed from raw windows, not squared after averaging.
    squares=[]
    for method in METHODS:
        group=[r for r in raw if r["method"]==method]
        squares.append(dict(method=method,window_count=len(group),
                            before_mean_squared=mean(float(r["c_total_terminal_q"])**2 for r in group),
                            oracle_mean_squared=mean(float(r["b_squared"]) for r in group),
                            oracle_worsens_frequency=mean(r["oracle_latent_worsens_squared_error"]=="True" for r in group)))
    def f5(fig):
        ax=fig.add_subplot(111)
        x=range(5)
        ax.bar([j-.2 for j in x],[r["before_mean_squared"] for r in squares],width=.4,
               label="Imagined latent",color="#177e9c")
        ax.bar([j+.2 for j in x],[r["oracle_mean_squared"] for r in squares],width=.4,
               label="True latent diagnostic",color="#c48825")
        ax.set_xticks(list(x),METHODS);ax.set_ylabel("Mean squared terminal-Q error")
        ax.legend(frameon=False);ax.grid(axis="y",alpha=.2)
        fig.suptitle("F5 · Oracle-latent replacement changes value error",weight="bold")
    register.append(_figure(root,"F5_oracle_latent_replacement",squares,f5,
        "The true latent is a diagnostic intervention, not a deployable planner. This paired comparison fixes action, Q heads and reference return."))

    condition_score=_mean_by(integrated,("method","condition"),("planning_mae","heldout_return_mean"))
    def f6(fig):
        axes=fig.subplots(1,2)
        for method in METHODS:
            items={r["condition"]:r for r in condition_score if r["method"]==method}
            axes[0].plot(range(len(conditions)),[items[c]["planning_mae"] for c in conditions],
                         color=COLORS[method],marker="o",markersize=4,
                         linestyle=":" if method=="Frozen" else "-",label=method)
            axes[1].plot(range(len(conditions)),[items[c]["heldout_return_mean"] for c in conditions],
                         color=COLORS[method],marker="o",markersize=4,
                         linestyle=":" if method=="Frozen" else "-",label=method)
        for ax,title in zip(axes,("Full H3 planning-score MAE","Held-out closed-loop return")):
            ax.set_xticks(range(len(conditions)),labels,rotation=35,ha="right")
            ax.set_title(title);ax.grid(alpha=.2)
        axes[1].legend(frameon=False,ncol=2,fontsize=8)
        fig.suptitle("F6 · Planning-score error and independently evaluated control",weight="bold")
    register.append(_figure(root,"F6_score_error_control",condition_score,f6,
        "Separate condition panels of score error and P4-A closed-loop return. Association does not establish that Q adaptation caused control change."))

    write_csv(root/"figure_register.csv",register)
    negative=sum(r["interaction_2ab"]<0 for r in per_method_condition)
    worsens=sum(r["oracle_latent_worsens_squared_error"]=="True" for r in raw)
    findings=["# Terminal-Q findings","",
              f"Evaluated {len(raw)} checkpoint × shared-bank windows across ten shifted conditions.",
              f"Mean 2AB is negative in {negative}/{len(per_method_condition)} method × condition cells; "
              f"oracle-latent replacement increases squared error in {worsens}/{len(raw)} individual windows.",
              "", "## Method summaries", "",
              "Metrics below first aggregate the 20 common reference windows within a checkpoint, then "
              "average checkpoints across conditions and adaptation seeds. Frozen has one checkpoint per condition.",
              "", "| Method | Cells | H3 MSE | A MAE | B MAE | C MAE | Planning MAE | Held-out return |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        items=[r for r in integrated if r["method"]==method]
        findings.append("| " + method + " | " + str(len(items)) + " | " +
                        " | ".join(f"{mean(float(r[field]) for r in items):.4g}" for field in
                                  ("h3_latent_mse","a_mae","b_mae","c_mae","planning_mae",
                                   "heldout_return_mean")) + " |")
    paired=read_csv(root/"paired_d_vs_dq_contrasts.csv")
    findings += ["", "## Matched DQ − D differences", "",
                 "Each contrast matches physical condition and adaptation seed; negative error differences "
                 "favor DQ. Return differences use existing P4-A held-out episodes.",
                 "", "| Pair | Matched cells | Δ H3 MSE | Δ B MAE | Δ C MAE | Δ Planning MAE | Δ return |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
    for method in ("D1-Adam","DH-Adam"):
        items=[r for r in paired if r["d_method"]==method]
        findings.append("| " + method + " → " + items[0]["dq_method"] + " | " + str(len(items)) + " | " +
                        " | ".join(f"{mean(float(r[field]) for r in items):+.4g}" for field in
                                  ("h3_latent_mse_dq_minus_d","b_mae_dq_minus_d","c_mae_dq_minus_d",
                                   "planning_mae_dq_minus_d","heldout_return_mean_dq_minus_d")) + " |")
        score_changes=[float(r["planning_mae_dq_minus_d"]) for r in items]
        return_changes=[float(r["heldout_return_mean_dq_minus_d"]) for r in items]
        correlation=_pearson(score_changes,return_changes)
        findings.append(f"Matched {method} pairs: descriptive Pearson correlation between Δ planning MAE "
                        f"and Δ held-out return = {correlation:.3g}." if correlation is not None else
                        f"Matched {method} pairs: correlation undefined because one contrast is constant.")
    findings += ["", "These are observational comparisons of separately adapted checkpoints. "
                 "The algebraic A/B/C and squared-error identities hold per window; their observed magnitudes "
                 "do not by themselves identify the cause of control changes."]
    (root/"findings.md").write_text("\n".join(findings)+"\n")
    (root/"limitations.md").write_text(
        "# Limitations\n\n- The common terminal action and continuation are recorded from the Frozen closed-loop MPC policy. "
        "TD-MPC2 critic targets instead sample the policy prior and use min of two target-Q heads; planner scoring "
        "uses mean of two sampled online-Q heads. This reference is an observational Frozen-MPC policy return, "
        "not a direct calibration of the learned target policy.\n"
        "- Reference Q is the observed discounted simulator return from step 3 to the 1000-step episode truncation. "
        "It is a finite-horizon Monte-Carlo sample and omits any post-truncation tail.\n"
        "- One initial window per held-out trajectory gives 20 reference samples per condition. All methods share "
        "those samples; uncertainty should not treat checkpoint × bank rows as independent training replicates.\n"
        "- The matched-reference H3 MSE uses the first window of each trajectory; the reused Final-B H3 MSE "
        "averages many windows per trajectory. They are labeled separately.\n"
        "- Terminal action is fixed to the recorded Frozen-MPC action, so the probe holds actions constant rather "
        "than exactly reproducing each adapted model's stochastic terminal policy action. The full score is a "
        "fixed-action candidate score, not the actual action selected by MPPI.\n"
        "- Oracle-latent replacement is diagnostic. Matched return association is observational and cannot "
        "identify the cause of control improvements.\n")
    return register

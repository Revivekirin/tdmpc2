"""Five restrained terminal-Q decision figures and four scoped hypothesis verdicts."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean
import math

from .final_b_evaluation import read_csv,write_csv
from .terminal_q_figures import COLORS,_figure

METHODS=("Frozen","D1-Adam","DH-Adam","DQ1-Adam","DQH-Adam")
DQ=("DQ1-Adam","DQH-Adam")


def _avg(rows,key):return mean(float(r[key]) for r in rows)


def _spearman(x,y):
    from .tq_decision_core import _pearson,_ranks
    if len(x)<3:return float("nan")
    return _pearson(_ranks(x),_ranks(y))


def _bootstrap_mean_ci(values,seed=1515):
    import numpy as np
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(seed)
    estimates=np.mean(rng.choice(values,size=(2000,len(values)),replace=True),axis=1)
    return tuple(float(v) for v in np.quantile(estimates,[.025,.975]))


def render(output,part_a):
    root=Path(output)
    metrics=read_csv(root/"relative_error_metrics.csv")
    candidates=read_csv(root/"candidate_scores.csv")
    pairs=read_csv(root/"paired_intervention_contrasts.csv")
    baseline=read_csv(Path(part_a)/"nominal_q_baseline.csv")
    controlled=read_csv(Path(part_a)/"controlled_dynamics_value_shift.csv")
    summary=read_csv(Path(part_a)/"critic_recovery_summary.csv")
    if (len(metrics),len(candidates),len(pairs))!=(570,4560,180):
        raise ValueError("Decision figure coverage differs")
    conditions=sorted({r["condition"] for r in pairs})
    labels=[c.replace("bthigh_damping-k","d ").replace("torso_mass-k","m ") for c in conditions]
    original=[r for r in metrics if r["variant"]!="nominal_critic"]
    by_condition=defaultdict(list)
    for row in original:by_condition[(row["method"],row["condition"])].append(row)
    main=[]
    for method in METHODS:
        for condition in conditions:
            group=by_condition[(method,condition)]
            main.append(dict(method=method,condition=condition,
                adaptation_seeds=1 if method=="Frozen" else 3,
                evaluation_states=len(group),
                absolute_score_mae=_avg(group,"absolute_score_mae"),
                centered_score_mae=_avg(group,"centered_score_mae"),
                pairwise_score_difference_mae=_avg(group,"pairwise_score_difference_mae"),
                spearman=_avg(group,"spearman"),
                top_k_overlap=_avg(group,"top_k_overlap"),
                finite_candidate_regret=_avg(group,"finite_candidate_regret"),
                weight_total_variation=_avg(group,"weight_total_variation")))
    register=[]
    def draw07(fig):
        axes=fig.subplots(1,2,sharex=True)
        for ax,field,title in zip(axes,("absolute_score_mae","centered_score_mae"),
                                  ("Absolute error","Candidate-centered error")):
            for method in METHODS:
                values={r["condition"]:r[field] for r in main if r["method"]==method}
                ax.plot(range(10),[values[c] for c in conditions],marker="o",markersize=3,
                        color=COLORS[method],linestyle=":" if method=="Frozen" else "-",label=method)
            ax.set_title(title);ax.set_xticks(range(10),labels,rotation=40,ha="right")
            ax.set_ylabel("Mean absolute planning-score error");ax.grid(alpha=.2)
        axes[1].legend(frameon=False,ncol=2,fontsize=8)
        fig.suptitle("F07 · Absolute and candidate-relative score error",weight="bold")
    register.append(_figure(root,"F07_absolute_centered_score_error",main,draw07,
        "Ten shifts; 3 held-out simulator seeds and 8 shared candidates. Mean over evaluation states then adaptation seeds; Frozen has one model."))
    def draw08(fig):
        axes=fig.subplots(1,2,sharex=True)
        for ax,field,title in zip(axes,("spearman","finite_candidate_regret"),
                                  ("Candidate rank correlation","Finite-candidate argmax regret")):
            for method in METHODS:
                values={r["condition"]:r[field] for r in main if r["method"]==method}
                ax.plot(range(10),[values[c] for c in conditions],marker="o",markersize=3,
                        color=COLORS[method],linestyle=":" if method=="Frozen" else "-")
            ax.set_title(title);ax.set_xticks(range(10),labels,rotation=40,ha="right")
            ax.grid(alpha=.2)
        axes[0].set_ylim(-1.05,1.05)
        fig.suptitle("F08 · Common-candidate ranking and regret",weight="bold")
    register.append(_figure(root,"F08_ranking_finite_regret",main,draw08,
        "Candidate-set argmax diagnostic, not actual MPPI optimality. MPPI-like softmax weight total variation is retained in the source CSV."))
    intervention=defaultdict(list)
    for row in metrics:
        if row["method"] in DQ:intervention[(row["method"],row["variant"])].append(row)
    f09=[dict(method=method,variant=variant,cells=len(intervention[(method,variant)]),
               true_latent_q_mae=_avg(intervention[(method,variant)],"true_latent_q_mae"),
               centered_score_mae=_avg(intervention[(method,variant)],"centered_score_mae"),
               finite_candidate_regret=_avg(intervention[(method,variant)],"finite_candidate_regret"))
         for method in DQ for variant in ("nominal_critic","adapted_critic")]
    def draw09(fig):
        axes=fig.subplots(1,3)
        for ax,field,title in zip(axes,("true_latent_q_mae","centered_score_mae","finite_candidate_regret"),
                                  ("True-latent Q MAE","Centered score MAE","Finite-set regret")):
            width=.32
            for index,variant in enumerate(("nominal_critic","adapted_critic")):
                ax.bar([j+(index-.5)*width for j in range(2)],
                       [next(r[field] for r in f09 if r["method"]==m and r["variant"]==variant)
                        for m in DQ],width,label=variant.replace("_"," "),
                       color="#777b83" if index==0 else "#c48825")
            ax.set_xticks(range(2),DQ);ax.set_title(title);ax.grid(axis="y",alpha=.2)
        axes[-1].legend(frameon=False,fontsize=8)
        fig.suptitle("F09 · Same DQ predictor, original versus adapted critic",weight="bold")
    register.append(_figure(root,"F09_same_dynamics_critic_swap",f09,draw09,
        "Only online planner Q tensors are exchanged. Candidate action sets and evaluation references are identical."))
    f10=[]
    for method in DQ:
        for condition in conditions:
            group=[r for r in pairs if r["method"]==method and r["condition"]==condition]
            if len(group)!=9:raise ValueError("Intervention condition/seed coverage differs")
            f10.append(dict(method=method,condition=condition,paired_episodes=len(group),
                adaptation_seeds=3,mean_delta_j_q=_avg(group,"delta_j_q"),
                mean_delta_b_q=_avg(group,"delta_b_q"),
                mean_delta_regret_q=_avg(group,"delta_regret_q")))
    def draw10(fig):
        axes=fig.subplots(1,2,sharey=True)
        for ax,method in zip(axes,DQ):
            values={r["condition"]:r["mean_delta_j_q"] for r in f10 if r["method"]==method}
            vals=[values[c] for c in conditions]
            ax.barh(range(10),vals,color=["#4e9a56" if v>=0 else "#c48825" for v in vals])
            ax.axvline(0,color="black",linewidth=.8)
            ax.set_yticks(range(10),labels);ax.set_title(method);ax.set_xlabel("Adapted Q − nominal Q return")
            ax.grid(axis="x",alpha=.2)
        fig.suptitle("F10 · Paired closed-loop control under critic-only intervention",weight="bold")
    register.append(_figure(root,"F10_critic_only_control_delta",f10,draw10,
        "Three adaptation seeds × three matched evaluation seeds per condition/method. Same DQ dynamics, encoder, actor prior and planner settings."))
    def draw11(fig):
        axes=fig.subplots(1,3,sharey=True)
        specs=(("mean_delta_b_q","Δ true-latent Q MAE"),
               ("mean_delta_regret_q","Δ finite-set regret"),
               ("mean_delta_j_q","Δ actual return"))
        for ax,(field,title) in zip(axes,specs):
            import numpy as np
            data=np.asarray([[next(r[field] for r in f10 if r["method"]==m and r["condition"]==c)
                              for m in DQ] for c in conditions])
            limit=max(abs(float(data.min())),abs(float(data.max())),1e-12)
            im=ax.imshow(data,cmap="RdBu_r",vmin=-limit,vmax=limit,aspect="auto")
            ax.set_xticks(range(2),DQ,rotation=35,ha="right")
            ax.set_yticks(range(10),labels);ax.set_title(title)
            fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
        fig.suptitle("F11 · Critic discrepancy, finite decisions and control",weight="bold")
    register.append(_figure(root,"F11_critic_rank_control_relationship",f10,draw11,
        "Matched changes are descriptive. The critic-only intervention is causal for the exchanged Q module; Q-error magnitude is not separately randomized."))
    write_csv(root/"figure_register.csv",register)
    prior=[r for r in baseline if r["reference_policy"]=="frozen_stochastic_policy_prior"]
    nominal_mae=mean(abs(float(r["b_intrinsic_critic"])) for r in prior if r["condition"]=="nominal")
    h1_count=sum(mean(abs(float(r["b_intrinsic_critic"])) for r in prior if r["condition"]==c)>nominal_mae
                 for c in conditions)
    h1="SUPPORTED" if h1_count>=8 else "PARTIALLY_SUPPORTED" if h1_count>=6 else "NOT_SUPPORTED"
    h2_count=sum(mean(abs(float(r["delta_q_shift"])) for r in controlled if r["condition"]==c)>1e-6
                 for c in conditions)
    h2="SUPPORTED" if h2_count==10 else "PARTIALLY_SUPPORTED" if h2_count>=6 else "NOT_SUPPORTED"
    dq_summary=[r for r in summary if r["method"] in DQ]
    h3_count=sum(float(r["true_latent_mae"])>nominal_mae for r in dq_summary)
    h3="SUPPORTED" if h3_count>=45 else "PARTIALLY_SUPPORTED" if h3_count>=30 else "NOT_SUPPORTED"
    # Reduce repeated evaluation seeds before treating adaptation seeds as independent cells.
    by_cell=defaultdict(list)
    for r in pairs:by_cell[(r["condition"],r["method"],r["adaptation_seed"])].append(r)
    cell=[dict(condition=key[0],delta_j_q=_avg(v,"delta_j_q"),delta_b_q=_avg(v,"delta_b_q"),
               delta_regret_q=_avg(v,"delta_regret_q")) for key,v in by_cell.items()]
    j=[r["delta_j_q"] for r in cell];b=[r["delta_b_q"] for r in cell]
    regret=[r["delta_regret_q"] for r in cell]
    condition_means={condition:{field:mean(r[field] for r in cell if r["condition"]==condition)
                                for field in ("delta_j_q","delta_b_q","delta_regret_q")}
                     for condition in conditions}
    ci=_bootstrap_mean_ci([condition_means[c]["delta_j_q"] for c in conditions])
    centered=lambda field:[r[field]-condition_means[r["condition"]][field] for r in cell]
    rho_b=_spearman(centered("delta_b_q"),centered("delta_j_q"))
    rho_regret=_spearman(centered("delta_regret_q"),centered("delta_j_q"))
    return_effect=ci[0]>0 or ci[1]<0
    if return_effect and rho_b<-.3 and rho_regret<-.3:h4="SUPPORTED"
    elif return_effect or rho_b<-.3 or rho_regret<-.3:h4="PARTIALLY_SUPPORTED"
    elif abs(rho_b)<.1 and abs(rho_regret)<.1:h4="NOT_SUPPORTED"
    else:h4="INCONCLUSIVE"
    verdict=[dict(hypothesis="H1",status=h1,
                  criterion="shifted Frozen B MAE > nominal in >=8/10 conditions",
                  evidence=f"{h1_count}/10; nominal B MAE={nominal_mae:.5g}"),
             dict(hypothesis="H2",status=h2,
                  criterion="same-state value-change magnitude >1e-6 in all 10 conditions; signed identity verified in Part A",
                  evidence=f"{h2_count}/10"),
             dict(hypothesis="H3",status=h3,
                  criterion="DQ true-latent Q MAE remains above nominal Frozen B MAE in >=45/60 DQ cells",
                  evidence=f"{h3_count}/{len(dq_summary)} DQ cells; nominal MAE={nominal_mae:.5g}"),
             dict(hypothesis="H4",status=h4,
                  criterion="critic-only mean return CI excludes zero and paired Q-error/regret Spearman both <-0.3",
                  evidence=f"60 checkpoint pairs; mean ΔJ={mean(j):.5g}; condition-cluster 95% bootstrap CI=({ci[0]:.5g},{ci[1]:.5g}); within-condition rho(B,J)={rho_b:.3g}; rho(regret,J)={rho_regret:.3g}")]
    write_csv(root/"final_hypothesis_verdict.csv",verdict)
    (root/"findings.md").write_text("# Final terminal-Q decision analysis\n\n"+
        "\n".join(f"- {r['hypothesis']}: **{r['status']}**. {r['evidence']}" for r in verdict)+"\n\n"+
        "All results use common finite candidate sets and matched intervention episodes. "
        "The Part A nominal policy-prior B MAE is the predeclared H3 recovery threshold.\n")
    (root/"limitations.md").write_text("# Limitations\n\n"
        "- The 8 candidate sequences comprise a recorded Frozen-MPC prefix, one frozen policy-prior "
        "sequence and six clipped Gaussian first-iteration samples. Their ranking and regret are finite-set "
        "diagnostics, not the actual 512-sample, 6-iteration MPPI objective or an optimality gap.\n"
        "- Candidate score and simulator reference share a terminal action sampled from the true latent. "
        "The deployed planner samples its terminal action from the imagined latent; this controlled "
        "choice isolates model score differences but changes planner semantics.\n"
        "- The prior-policy continuation is finite to the 1000-step truncation and has four MC repeats. "
        "Its terminal Q reference still differs from the bootstrapped target-network TD target.\n"
        "- Critic-only control swaps only the online Q tensors used by the planner. The DQ predictor and "
        "other modules are held fixed and restored. This identifies the module intervention effect, "
        "not the causal effect of a particular Q discrepancy metric.\n"
        "- H1 compares different visitation distributions. H3 uses nominal Frozen MAE as a practical "
        "recovery threshold, not a theoretical calibration criterion. H4 associations use 60 checkpoint "
        "pairs after averaging three evaluation seeds. The bootstrap clusters by condition and the "
        "correlations are condition-centered, but method-level confounding can remain.\n")
    return register

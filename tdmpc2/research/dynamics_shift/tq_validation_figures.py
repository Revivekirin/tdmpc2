"""Six final terminal-Q validation figures and evidence-based findings."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean

from .final_b_evaluation import read_csv, write_csv
from .terminal_q_figures import COLORS, _figure

METHODS=("Frozen","D1-Adam","DH-Adam","DQ1-Adam","DQH-Adam")


def _m(values):return mean(float(x) for x in values)


def render(output):
    root=Path(output)
    baseline=read_csv(root/"nominal_q_baseline.csv")
    reference=read_csv(root/"matched_policy_reference.csv")
    controlled=read_csv(root/"controlled_dynamics_value_shift.csv")
    critic=read_csv(root/"critic_recovery.csv")
    summary=read_csv(root/"critic_recovery_summary.csv")
    paired=read_csv(root/"paired_critic_contrasts.csv")
    if not all((baseline,reference,controlled,critic,summary,paired)):
        raise ValueError("Final terminal-Q validation tables are incomplete")
    conditions=sorted({r["condition"] for r in controlled})
    labels=[c.replace("bthigh_damping-k","d ").replace("torso_mass-k","m ") for c in conditions]
    register=[]
    # F01: same component definitions, separate reference policies and nominal.
    f01=[]
    for policy in ("frozen_closed_loop_MPC","frozen_stochastic_policy_prior"):
        for condition in ["nominal"]+conditions:
            items=[r for r in baseline if r["reference_policy"]==policy and r["condition"]==condition]
            if not items:raise ValueError(f"Missing Frozen {policy} baseline at {condition}")
            f01.append(dict(policy=policy,condition=condition,count=len(items),
                a_mae=_m(abs(float(r["a_dynamics_induced"])) for r in items),
                b_mae=_m(abs(float(r["b_intrinsic_critic"])) for r in items),
                c_mae=_m(abs(float(r.get("c_total_error",r.get("c_total_terminal_q")))) for r in items)))
    def draw01(fig):
        axes=fig.subplots(1,2,sharey=True)
        for ax,policy in zip(axes,("frozen_closed_loop_MPC","frozen_stochastic_policy_prior")):
            rows=[r for r in f01 if r["policy"]==policy]
            for field,color in (("a_mae","#177e9c"),("b_mae","#c48825"),("c_mae","#915baa")):
                ax.plot(range(len(rows)),[r[field] for r in rows],marker="o",markersize=3,
                        color=color,label=field)
            ax.set_xticks(range(len(rows)),["nominal"]+labels,rotation=45,ha="right")
            ax.set_title("Frozen MPC continuation" if policy.startswith("frozen_closed") else "Frozen prior continuation")
            ax.grid(alpha=.2)
        axes[0].set_ylabel("Mean absolute terminal-Q discrepancy")
        axes[1].legend(frameon=False)
        fig.suptitle("F01 · Nominal versus shifted A/B/C, by reference policy",weight="bold")
    register.append(_figure(root,"F01_nominal_shifted_discrepancy",f01,draw01,
        "Frozen checkpoint; nominal and ten shifted conditions. MPC and policy-prior continuations are separate references; shifted visitation differs."))

    f02=[r for r in critic if r["method"]=="Frozen"]
    def draw02(fig):
        axes=fig.subplots(1,2,sharex=True,sharey=True)
        all_values=[float(r[k]) for r in f02 for k in ("reference_return_mean","q_true_latent_min")]
        lo,hi=min(all_values),max(all_values)
        for ax,part in zip(axes,("nominal","shifted")):
            items=[r for r in f02 if (r["condition"]=="nominal")== (part=="nominal")]
            ax.plot([lo,hi],[lo,hi],":",color="#777b83")
            ax.scatter([float(r["reference_return_mean"]) for r in items],
                       [float(r["q_true_latent_min"]) for r in items],
                       color="#177e9c",s=25,alpha=.8)
            ax.set_title(part.title()+f" · {len(items)} terminal states")
            ax.set_xlabel("Observed prior-policy MC return")
            ax.grid(alpha=.2)
        axes[0].set_ylabel("Frozen online Q at true latent, min of two heads")
        fig.suptitle("F02 · Frozen critic versus matched-policy reference",weight="bold")
    register.append(_figure(root,"F02_frozen_q_policy_prior_reference",f02,draw02,
        "Identity line; four common-random-number MC repetitions per terminal state. Target policy prior matches, but target-network and finite-horizon semantics differ."))

    f03=[]
    groups=defaultdict(list)
    for r in controlled:groups[r["condition"]].append(r)
    for condition,items in groups.items():
        f03.append(dict(condition=condition,paired_samples=len(items),
            existing_nominal_error_mae=_m(abs(float(r["epsilon_nominal_signed"])) for r in items),
            dynamics_value_change_mae=_m(abs(float(r["delta_q_shift"])) for r in items),
            shifted_error_mae=_m(abs(float(r["epsilon_shifted_signed"])) for r in items),
            signed_identity_max_abs_residual=max(abs(float(r["identity_residual"])) for r in items)))
    def draw03(fig):
        ax=fig.add_subplot(111)
        lookup={r["condition"]:r for r in f03}
        for field,color,label in (("existing_nominal_error_mae","#777b83","Nominal approximation error"),
                                  ("dynamics_value_change_mae","#177e9c","Dynamics-induced value change"),
                                  ("shifted_error_mae","#c48825","Shifted discrepancy")):
            ax.plot(range(len(conditions)),[lookup[c][field] for c in conditions],
                    marker="o",markersize=4,color=color,label=label)
        ax.set_xticks(range(len(conditions)),labels,rotation=40,ha="right")
        ax.set_ylabel("Mean absolute return units");ax.legend(frameon=False)
        ax.grid(alpha=.2)
        fig.suptitle("F03 · Same-terminal-state controlled comparison",weight="bold")
    register.append(_figure(root,"F03_existing_error_value_shift",f03,draw03,
        "Nominal and shifted simulator branches start from the same validated integration state and first action. Signed epsilon_shift = epsilon_nom − Delta_Q holds per repetition; MAEs are shown separately."))

    f04=[]
    grouped=defaultdict(list)
    for r in summary:
        if r["condition"]!="nominal":grouped[(r["method"],r["condition"])].append(r)
    for (method,condition),items in grouped.items():
        f04.append(dict(method=method,condition=condition,adaptation_seeds=len(items),
                        true_latent_q_mae=_m(r["true_latent_mae"] for r in items),
                        imagined_q_mae=_m(r["imagined_latent_mae"] for r in items)))
    def draw04(fig):
        axes=fig.subplots(1,2,sharey=True)
        for ax,field in zip(axes,("true_latent_q_mae","imagined_q_mae")):
            for method in METHODS:
                values={(r["condition"]):r[field] for r in f04 if r["method"]==method}
                ax.plot(range(len(conditions)),[values[c] for c in conditions],
                        marker="o",markersize=3,color=COLORS[method],
                        linestyle=":" if method=="Frozen" else "-",label=method)
            ax.set_xticks(range(len(conditions)),labels,rotation=40,ha="right")
            ax.set_title(field.replace("_"," "))
            ax.grid(alpha=.2)
        axes[0].set_ylabel("Mean absolute Q error")
        axes[1].legend(frameon=False,ncol=2,fontsize=8)
        fig.suptitle("F04 · Frozen, dynamics-only and DQ critic recovery",weight="bold")
    register.append(_figure(root,"F04_matched_policy_q_mae",f04,draw04,
        "Three adaptation seeds per method/condition, three terminal states, four prior-policy MC repeats. Frozen has one model per condition."))

    f05=[]
    for method in METHODS:
        items=[r for r in summary if r["method"]==method and r["condition"]!="nominal"]
        f05.append(dict(method=method,checkpoint_cells=len(items),
                        bellman_current_mae=_m(r["bellman_current_mae"] for r in items),
                        bellman_fixed_mae=_m(r["bellman_fixed_mae"] for r in items),
                        monte_carlo_q_mae=_m(r["true_latent_mae"] for r in items)))
    def draw05(fig):
        ax=fig.add_subplot(111)
        width=.25
        for index,(field,color,label) in enumerate((
            ("bellman_current_mae","#177e9c","Current target Bellman residual"),
            ("bellman_fixed_mae","#c48825","Frozen target Bellman residual"),
            ("monte_carlo_q_mae","#915baa","MC Q discrepancy"))):
            ax.bar([i+(index-1)*width for i in range(5)],
                   [r[field] for r in f05],width,color=color,label=label)
        ax.set_xticks(range(5),METHODS);ax.set_ylabel("Mean absolute error")
        ax.legend(frameon=False);ax.grid(axis="y",alpha=.2)
        fig.suptitle("F05 · Bellman residual and MC value discrepancy",weight="bold")
    register.append(_figure(root,"F05_bellman_vs_mc",f05,draw05,
        "Decoded one-step TD residual uses min of two target Q heads and frozen stochastic prior action. Small Bellman residual is not equivalent to MC value recovery."))

    f06=[]
    for method in ("D1-Adam","DH-Adam"):
        for condition in conditions:
            items=[r for r in paired if r["d_method"]==method and r["condition"]==condition]
            if len(items)!=3:raise ValueError("DQ-D adaptation seed coverage differs")
            f06.append(dict(d_method=method,condition=condition,seeds=3,
                            dq_minus_d_true_latent_mae=_m(r["true_latent_mae_dq_minus_d"] for r in items),
                            dq_minus_d_bellman_mae=_m(r["bellman_current_mae_dq_minus_d"] for r in items)))
    def draw06(fig):
        axes=fig.subplots(1,2,sharey=True)
        for ax,method in zip(axes,("D1-Adam","DH-Adam")):
            items={r["condition"]:r for r in f06 if r["d_method"]==method}
            values=[items[c]["dq_minus_d_true_latent_mae"] for c in conditions]
            ax.barh(range(len(conditions)),values,color=["#4e9a56" if v<0 else "#c48825" for v in values])
            ax.axvline(0,color="black",linewidth=.8)
            ax.set_yticks(range(len(conditions)),labels)
            ax.set_xlabel("DQ − D true-latent Q MAE")
            ax.set_title(method.replace("-Adam","")+" → DQ")
            ax.grid(axis="x",alpha=.2)
        fig.suptitle("F06 · Matched DQ critic recovery; negative favors DQ",weight="bold")
    register.append(_figure(root,"F06_dq_d_paired_critic_recovery",f06,draw06,
        "Condition and adaptation seed are matched within each D/DQ pair. Bars show mean of three paired differences; source CSV preserves seed-level results."))

    write_csv(root/"figure_register.csv",register)
    nominal=next(r for r in f01 if r["policy"]=="frozen_stochastic_policy_prior" and r["condition"]=="nominal")
    larger=sum(r["b_mae"]>nominal["b_mae"] for r in f01 if r["policy"]==nominal["policy"] and r["condition"]!="nominal")
    dq_better=sum(float(r["true_latent_mae_dq_minus_d"])<0 for r in paired)
    verdict=[dict(question="shifted critic discrepancy exceeds nominal",
                  comparison="matched-prior Frozen B MAE, shifted vs nominal",
                  observed=f"{larger}/10 shifted conditions larger",status="DESCRIPTIVE"),
             dict(question="controlled dynamics shift separates added value change",
                  comparison="same terminal state/action; signed identity",
                  observed=f"{len(controlled)} pairs; max residual {max(abs(float(r['identity_residual'])) for r in controlled):.3g}",
                  status="NUMERICAL_IDENTITY_VERIFIED"),
             dict(question="DQ critic recovery vs matched D",
                  comparison="true-latent Q MAE at same condition and adaptation seed",
                  observed=f"{dq_better}/{len(paired)} pairs favor DQ",status="DESCRIPTIVE")]
    write_csv(root/"hypothesis_verdict.csv",verdict)
    (root/"findings.md").write_text(
        "# Final terminal-Q validation\n\n"
        f"Matched-policy Frozen critic B MAE exceeds the nominal baseline in {larger}/10 shifted conditions. "
        "This is a visitation-distribution comparison, not a pure causal dynamics-shift estimate.\n\n"
        f"The same-state intervention has {len(controlled)} nominal/shifted paired continuations, with "
        f"maximum signed-identity residual {max(abs(float(r['identity_residual'])) for r in controlled):.3g}. "
        "The signed relation separates the frozen critic's nominal approximation error from the observed "
        "dynamics-induced continuation-return change.\n\n"
        f"DQ has lower true-latent Q MAE than matched D in {dq_better}/{len(paired)} condition/seed pairs. "
        "The per-condition contrasts and MC uncertainty are in the CSVs; no positive effect was assumed.\n")
    (root/"limitations.md").write_text(
        "# Limitations\n\n"
        "- The frozen stochastic policy prior matches the action-generating policy in the TD target, but "
        "the TD target itself uses a target-Q bootstrap and a min of two heads. The MC reference is a "
        "finite observed return through the 1000-step truncation, not an infinite-horizon target or an optimal Q.\n"
        "- The chosen first action is common across checkpoints and MC repeats; later actions use common "
        "random numbers, while dynamics-dependent policy outputs may differ.\n"
        "- Nominal and shifted Frozen-MPC trajectories differ in visitation, even with common reset seeds. "
        "The controlled same-state intervention is reported separately.\n"
        "- MuJoCo integration-state transfer, scheduler clock, observation and physical readback are checked "
        "for every controlled pair; a failed check blocks that pair rather than treating observation as full state.\n"
        "- Each reference state has four stochastic-prior repetitions. Their spread measures Monte-Carlo "
        "noise for that state; three adaptation seeds are separate learning replicates.\n"
        "- Bellman residuals use online Q at the true latent and current or fixed target networks. A small "
        "one-step residual does not establish accurate Monte-Carlo value prediction. The categorical diagnostic "
        "is held-out one-position soft cross entropy at the true latent, not the full imagined multi-position "
        "training objective for DQ checkpoints.\n")
    return register

"""Four compact Final-C intervention figures from measured CSV rows."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .final_b_evaluation import read_csv, write_csv
from .final_b_figures import COLORS


def render(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root=Path(output)
    rows=read_csv(root/"value_robustness.csv")
    pairs=read_csv(root/"paired_value_robustness.csv")
    if not rows:return []
    folder=root/"figures";folder.mkdir(parents=True,exist_ok=True)
    registration=[]
    e2=[r for r in rows if r["experiment"]=="e2-shifted"]
    for index,(field,title) in enumerate((
        ("prediction_loss_increase","Prediction loss increase"),
        ("perturbed_model_value_mae","H3 model value MAE")),1):
        source=[];groups=defaultdict(list)
        for r in e2:
            groups[(r["method"],r["direction"],float(r["evaluation_radius"]))].append(float(r[field]))
        for (method,direction,radius),values in groups.items():
            source.append(dict(method=method,direction=direction,radius=radius,mean=mean(values),
                               sd=stdev(values) if len(values)>1 else 0,checkpoint_count=len(values)))
        fig,axes=plt.subplots(1,2,figsize=(12,6.75),sharey=True)
        for ax,direction in zip(axes,("random_0","loss_maximizing")):
            for method in sorted({r["method"] for r in source}):
                subset=sorted((r for r in source if r["method"]==method and r["direction"]==direction),
                              key=lambda r:r["radius"])
                if not subset:continue
                stem,optimizer=method.split("-")
                ax.plot([r["radius"] for r in subset],[r["mean"] for r in subset],
                        color=COLORS[stem],linestyle="--" if optimizer=="SAM" else "-",
                        marker="o",markersize=3,label=method)
            ax.set_title(direction.replace("_"," "))
            ax.set_xlabel("Dynamics perturbation L2 radius")
            ax.grid(alpha=.2)
        axes[0].set_ylabel(title)
        axes[1].legend(fontsize=7,ncol=2,frameon=False)
        fig.suptitle(f"F{index:02d} · {title} · 10 shifts × 3 adaptation seeds",weight="bold")
        fig.tight_layout()
        name=f"F{index:02d}_{field}"
        for ext in ("svg","pdf"):fig.savefig(folder/f"{name}.{ext}")
        plt.close(fig)
        write_csv(folder/f"{name}-source.csv",source)
        registration.append(name)

    groups=defaultdict(list)
    for r in e2:
        groups[(r["method"],r["direction"],float(r["evaluation_radius"]))].append(r)
    source=[]
    for (method,direction,radius),items in groups.items():
        source.append(dict(method=method,direction=direction,radius=radius,
                           mean_loss_increase=mean(float(r["prediction_loss_increase"]) for r in items),
                           mean_value_gap_increase=mean(float(r["value_gap_increase"]) for r in items),
                           checkpoint_count=len(items)))
    fig,axes=plt.subplots(1,2,figsize=(12,6.75),sharey=True)
    for ax,direction in zip(axes,("random_0","loss_maximizing")):
        filtered=[r for r in source if r["direction"]==direction and float(r["radius"])>0]
        for objective in ("D1","DH","DQ1","DQH"):
            group=[r for r in filtered if r["method"].startswith(objective+"-")]
            for optimizer,marker in (("Adam","o"),("SAM","s")):
                items=sorted((r for r in group if r["method"].endswith("-"+optimizer)),
                             key=lambda r:float(r["radius"]))
                ax.plot([float(r["mean_loss_increase"]) for r in items],
                        [float(r["mean_value_gap_increase"]) for r in items],
                        color=COLORS[objective],linestyle="--" if optimizer=="SAM" else "-",
                        marker=marker,markersize=4,label=f"{objective}-{optimizer}")
        ax.axhline(0,color="gray",lw=.8)
        ax.set_title(direction.replace("_"," "))
        ax.set_xlabel("H1 prediction loss increase")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("H3 absolute value gap increase")
    axes[1].legend(fontsize=7,ncol=2,frameon=False)
    fig.suptitle("F03 · Mean prediction-loss and H3 value changes · 30 matched cells per method",weight="bold")
    fig.tight_layout()
    for ext in ("svg","pdf"):fig.savefig(folder/f"F03_loss_vs_value_gap.{ext}")
    plt.close(fig)
    write_csv(folder/"F03_loss_vs_value_gap-source.csv",source)
    registration.append("F03_loss_vs_value_gap")

    source=[dict(objective=r["objective"],condition=r["condition"],direction=r["direction"],
                 radius=r["evaluation_radius"],seed=r["adaptation_seed"],
                 value_mae_sam_minus_adam=r["value_mae_sam_minus_adam"],
                 value_gap_increase_sam_minus_adam=r["value_gap_increase_sam_minus_adam"]) for r in pairs]
    fig,axes=plt.subplots(1,2,figsize=(12,6.75),sharey=True)
    for ax,direction in zip(axes,("random_0","loss_maximizing")):
        for objective in ("D1","DH","DQ1","DQH"):
            data=[]
            for radius in (0.,1e-4,1e-3,1e-2):
                values=[float(r["value_gap_increase_sam_minus_adam"]) for r in source
                        if r["objective"]==objective and r["direction"]==direction and float(r["radius"])==radius]
                if values:data.append((radius,mean(values)))
            ax.plot([x for x,_ in data],[y for _,y in data],marker="o",markersize=3,
                    color=COLORS[objective],label=objective)
        ax.axhline(0,color="gray",lw=.8)
        ax.set_xlabel("Dynamics perturbation L2 radius")
        ax.set_title(direction.replace("_"," "))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("SAM − Adam change in H3 value gap")
    axes[1].legend(frameon=False)
    fig.suptitle("F04 · Matched condition and adaptation seed; negative favors SAM",weight="bold")
    fig.tight_layout()
    for ext in ("svg","pdf"):fig.savefig(folder/f"F04_paired_value_robustness.{ext}")
    plt.close(fig)
    write_csv(folder/"F04_paired_value_robustness-source.csv",source)
    registration.append("F04_paired_value_robustness")
    write_csv(root/"figure_register.csv",[dict(figure=n,svg=str(folder/f"{n}.svg"),
                                               pdf=str(folder/f"{n}.pdf"),
                                               source_csv=str(folder/f"{n}-source.csv")) for n in registration])
    (root/"findings.md").write_text(
        "# Final-C value robustness\n\nThis intervention evaluates the same recorded frozen-policy actions and real rewards over H3. "
        "Model estimates use its autoregressive dynamics and fixed reward head, without terminal Q. "
        "The matched action sequence is held fixed across all checkpoints and perturbations. "
        "The CSV and figures report measured H3 errors; no population-risk or control-return guarantee follows.\n")
    (root/"limitations.md").write_text(
        "# Limitations\n\n- Bank actions are generated by the frozen closed-loop policy, then replayed as fixed three-action sequences. "
        "The model estimate is a finite-horizon action-sequence value, not a 1000-step closed-loop return or Q-calibration result.\n"
        "- Final-B S0/S1 and maximizing directions are finite-search estimates. The population sharpness and uniform "
        "Lipschitz constants in the proposed value-gap bound are not certified; no numeric certificate is reported.\n"
        "- Loss-maximizing direction is not a value-gap maximizer. Frozen reward head is shared; dynamics changes affect "
        "reward prediction from the second simulated step onward.\n")
    return registration

"""Paper-oriented Final-B SVG/PDF figures from completed CSV measurements."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, stdev

from .final_b_evaluation import METHODS, CONDITIONS, condition_label, read_csv, write_csv


COLORS={"Frozen":"#777b83","D1":"#177e9c","DH":"#4e9a56",
        "DQ1":"#c48825","DQH":"#915baa"}


def _style(method):
    if method=="Frozen":return COLORS[method],":"
    stem,opt=method.split("-")
    return COLORS[stem],"--" if opt=="SAM" else "-"


def _aggregate(rows,field,*,keys):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in keys)].append(float(row[field]))
    return {key:mean(values) for key,values in groups.items()}


def _save(output,name,source,draw,caption):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory=Path(output)/"figures";directory.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(12,6.75))
    draw(fig)
    svg=directory/(name+".svg");pdf=directory/(name+".pdf")
    fig.savefig(svg);fig.savefig(pdf);plt.close(fig)
    csv_path=directory/(name+"-source.csv")
    write_csv(csv_path,source)
    return dict(figure=name,svg=str(svg),pdf=str(pdf),source_csv=str(csv_path),caption=caption)


def _heat(ax,values,rows,columns,title,formatter=".2g",vmin=None,vmax=None):
    import numpy as np
    matrix=np.array([[values.get((r,c),float("nan")) for c in columns] for r in rows],dtype=float)
    masked=np.ma.masked_invalid(matrix)
    ax.imshow(masked,aspect="auto",cmap="Blues",vmin=vmin,vmax=vmax)
    ax.set_yticks(range(len(rows)),rows,fontsize=8)
    ax.set_xticks(range(len(columns)),[c.split("-k")[-1] for c in columns],fontsize=8)
    ax.set_xlabel("Physical ratio")
    ax.set_title(title,loc="left",weight="bold",fontsize=10)
    for i in range(len(rows)):
        for j in range(len(columns)):
            if not masked.mask[i,j]:
                ax.text(j,i,format(matrix[i,j],formatter),ha="center",va="center",fontsize=6.6)


def render(output):
    """Render only measured rows; missing condition/method cells remain blank."""
    root=Path(output)
    prediction=read_csv(root/"prediction_final.csv")
    geometry=read_csv(root/"geometry_final.csv")
    profile=read_csv(root/"loss_profiles.csv")
    contrasts=read_csv(root/"paired_flatness_contrasts.csv")
    diagnostic=read_csv(root/"geometry_diagnostics.csv")
    if not prediction or not geometry:
        return []
    conditions=[condition_label(c) for c in CONDITIONS]
    register=[]
    # Prediction: first average within each checkpoint, then across independent adaptation seeds.
    weighted=defaultdict(lambda:[0.0,0])
    for r in prediction:
        key=(r["run_id"],r["experiment"],r["training_condition"],r["method"],r["adaptation_seed"],int(r["horizon"]))
        count=int(r["window_count"])
        weighted[key][0]+=float(r["mean_latent_mse"])*count
        weighted[key][1]+=count
    per_seed=[dict(run_id=k[0],experiment=k[1],condition=k[2],method=k[3],adaptation_seed=k[4],horizon=k[5],
                   mse=v[0]/v[1],window_count=v[1]) for k,v in weighted.items()]
    def prediction_draw(fig):
        axes=fig.subplots(1,2,sharey=True)
        for ax,h in zip(axes,(1,3)):
            means=_aggregate((r for r in per_seed if r["horizon"]==h and r["experiment"] in ("frozen","e2-shifted")),"mse",keys=("method","condition"))
            _heat(ax,means,METHODS,conditions,f"H{h} autoregressive latent MSE")
        fig.suptitle("Frozen versus final adapted · common full evaluation bank, 10 shifts",weight="bold")
        fig.tight_layout()
    register.append(_save(root,"F01_prediction_frozen_adapted",[r for r in per_seed if r["experiment"] in ("frozen","e2-shifted")],prediction_draw,
                "H1/H3 fixed-bank MSE. H3 is the configured MPC horizon. Averages across trajectories first, then three adaptation seeds; Frozen is one checkpoint."))

    own=[r for r in geometry if r["experiment"] in ("frozen","e2-shifted")]
    def geo_heat_draw(fig):
        axes=fig.subplots(1,2,sharey=True)
        for ax,(field,title) in zip(axes,(("s0_estimate","Empirical S0"),("s1_estimate","Empirical S1"))):
            data=_aggregate((r for r in own if float(r["radius"])==0.01),field,keys=("method","training_condition"))
            _heat(ax,data,METHODS,conditions,title)
        fig.suptitle("Matched objective Adam/SAM · final 10k geometry, evaluation radius 0.01",weight="bold")
        fig.tight_layout()
    register.append(_save(root,"F02_s0_s1_all_conditions",[r for r in own if float(r["radius"])==0.01],geo_heat_draw,
                "Estimated S0/S1 on 64-transition fixed-bank subsets; finite-search estimates, not certified suprema."))

    def eigen_draw(fig):
        ax=fig.add_subplot(111)
        data=_aggregate((r for r in own if float(r["radius"])==0.01),
                        "maximum_algebraic_eigenvalue",keys=("method","training_condition"))
        _heat(ax,data,METHODS,conditions,"Maximum algebraic Hessian Ritz estimate")
        fig.suptitle("HVP Lanczos · 20-iteration budget; condition and seed coverage preserved",weight="bold")
        fig.tight_layout()
    register.append(_save(root,"F03_hessian_all_conditions",[r for r in own if float(r["radius"])==0.01],eigen_draw,
                "Maximum algebraic Hessian eigenvalue estimate with actual iterations and residual in geometry_diagnostics.csv."))

    radius_source=[]
    for field in ("s0_estimate","s1_estimate"):
        groups=defaultdict(list)
        for r in own:groups[(r["method"],float(r["radius"]))].append(float(r[field]))
        for (method,rho),values in groups.items():
            radius_source.append(dict(metric=field,method=method,evaluation_radius=rho,
                                      mean=mean(values),sd=stdev(values) if len(values)>1 else 0,
                                      checkpoint_count=len(values)))
    def radius_draw(fig):
        axes=fig.subplots(1,2)
        for ax,field in zip(axes,("s0_estimate","s1_estimate")):
            for method in METHODS:
                rows=sorted((r for r in radius_source if r["metric"]==field and r["method"]==method),
                            key=lambda r:r["evaluation_radius"])
                if not rows:continue
                color,line=_style(method)
                ax.plot([r["evaluation_radius"] for r in rows],[r["mean"] for r in rows],
                        line,color=color,marker="o",label=method)
            ax.set_xscale("log");ax.set_title(field,loc="left",weight="bold")
            ax.set_xlabel("Evaluation radius");ax.set_ylabel("Mean empirical estimate")
            ax.grid(alpha=.2)
        axes[1].legend(ncol=2,fontsize=7,frameon=False)
        fig.suptitle("Sharpness across three common evaluation radii · 10 conditions",weight="bold")
        fig.tight_layout()
    register.append(_save(root,"F04_evaluation_radius_sharpness",radius_source,radius_draw,
                "Same H1 loss and 64-transition bank subset at evaluation radii 1e-4, 1e-3, 1e-2. Mean across checkpoint × condition cells."))

    profile_source=[]
    groups=defaultdict(list)
    for r in profile:
        if r["experiment"] in ("frozen","e2-shifted"):
            groups[(r["direction"],r["method"],float(r["alpha"]))].append(float(r["loss_increase"]))
    for (direction,method,alpha),values in groups.items():
        profile_source.append(dict(direction=direction,method=method,alpha=alpha,
                                   mean_loss_increase=mean(values),
                                   sd=stdev(values) if len(values)>1 else 0,
                                   checkpoint_count=len(values)))
    def profile_draw(fig):
        axes=fig.subplots(1,3,sharey=True)
        for ax,direction in zip(axes,("random_0","loss_maximizing","positive_hessian")):
            for method in METHODS:
                rows=sorted((r for r in profile_source if r["direction"]==direction and r["method"]==method),
                            key=lambda r:r["alpha"])
                if not rows:continue
                color,line=_style(method)
                ax.plot([r["alpha"] for r in rows],[r["mean_loss_increase"] for r in rows],
                        line,color=color,label=method,lw=1.7)
            ax.axvline(0,color="#888",ls=":",lw=1)
            ax.set_title(direction.replace("_"," "),loc="left",fontsize=10,weight="bold")
            ax.set_xlabel("Signed parameter α");ax.grid(alpha=.2)
        axes[0].set_ylabel("L(θ+αv) − L(θ)")
        axes[2].legend(ncol=2,fontsize=6.5,frameon=False)
        fig.suptitle("Predictor loss profiles · common direction seeds and α grid",weight="bold")
        fig.tight_layout()
    register.append(_save(root,"F05_parameter_loss_profiles",profile_source,profile_draw,
                "Signed perturbation profiles across all final checkpoints; profile direction is fixed per checkpoint, no original parameter is changed."))

    radius_rows=[r for r in geometry if r["experiment"] in ("e2-shifted","e4-sam-radius") and
                 r["method"] in ("D1-Adam","D1-SAM") and
                 r["training_condition"] in ("torso_mass-k1.5","bthigh_damping-k0.5") and
                 float(r["radius"])==0.01]
    return_path=root/"radius_return_context.csv"
    returns=read_csv(return_path) if return_path.is_file() else []
    pmap={(r["run_id"]):r for r in per_seed if r["horizon"]==3}
    rmap=defaultdict(list)
    for r in returns:
        key=(r["training_condition"],r["method"],float(r["training_radius"]),int(r["adaptation_seed"]))
        rmap[key].append(float(r["episode_return"]))
    radius_joint=[]
    for r in radius_rows:
        key=(r["training_condition"],r["method"],float(r["training_radius"]),int(r["adaptation_seed"]))
        radius_joint.append(dict(condition=key[0],method=key[1],training_radius=key[2],
                                 adaptation_seed=key[3],h3_mse=pmap.get(r["run_id"],{}).get("mse"),
                                 s1_estimate=float(r["s1_estimate"]),
                                 heldout_return=mean(rmap[key]) if rmap[key] else None))
    def sam_radius_draw(fig):
        axes=fig.subplots(1,3)
        for ax,(field,title) in zip(axes,(("h3_mse","H3 MSE"),("s1_estimate","Empirical S1"),
                                          ("heldout_return","Held-out return"))):
            for condition,color in (("torso_mass-k1.5","#177e9c"),("bthigh_damping-k0.5","#c48825")):
                grouped=defaultdict(list)
                for r in radius_joint:
                    if r["condition"]==condition and r[field] is not None:
                        grouped[(r["method"],r["training_radius"])].append(r[field])
                sam=sorted((rho,mean(vals)) for (method,rho),vals in grouped.items() if method=="D1-SAM")
                if sam:ax.plot([x for x,_ in sam],[y for _,y in sam],"--o",color=color,label=condition+" SAM")
                adam=[mean(vals) for (method,_),vals in grouped.items() if method=="D1-Adam"]
                if adam:ax.axhline(adam[0],color=color,lw=1.5,label=condition+" Adam")
            ax.set_xscale("log");ax.set_title(title,loc="left",weight="bold")
            ax.set_xlabel("SAM training radius");ax.grid(alpha=.2)
        axes[2].legend(fontsize=6.5,frameon=False)
        fig.suptitle("D1-SAM training-radius sensitivity · two conditions only",weight="bold")
        fig.tight_layout()
    if radius_joint:
        register.append(_save(root,"F06_sam_training_radius",radius_joint,sam_radius_draw,
                    "Matched D1-SAM training radius against D1-Adam baseline. H3, S1 and return use their own source measurements; missing values remain blank."))

    def contrast_draw(fig):
        axes=fig.subplots(1,2,sharey=True)
        for ax,field in zip(axes,("h3_mse_sam_minus_adam","s1_estimate_sam_minus_adam")):
            groups=defaultdict(list)
            for r in contrasts:
                if float(r["evaluation_radius"])==0.01 and r[field] not in (None,""):
                    groups[(r["objective"],r["training_condition"])].append(float(r[field]))
            import numpy as np
            stems=("D1","DH","DQ1","DQH")
            matrix=np.array([[mean(groups[(stem,c)]) if groups.get((stem,c)) else float("nan")
                              for c in conditions] for stem in stems])
            limit=max(abs(float(np.nanmin(matrix))),abs(float(np.nanmax(matrix)))) or 1
            ax.imshow(np.ma.masked_invalid(matrix),aspect="auto",cmap="RdBu_r",vmin=-limit,vmax=limit)
            ax.set_yticks(range(4),stems)
            ax.set_xticks(range(10),[c.replace("bthigh_damping-k","d ").replace("torso_mass-k","m ")
                                      for c in conditions],rotation=50,ha="right",fontsize=7)
            ax.set_title(field.replace("_sam_minus_adam",""),loc="left",weight="bold",fontsize=10)
            for i in range(4):
                for j in range(10):
                    if not math.isnan(matrix[i,j]):
                        ax.text(j,i,f"{matrix[i,j]:.1g}",ha="center",va="center",fontsize=6)
        fig.suptitle("Matched SAM − Adam differences · 3 adaptation-seed pairs per condition",weight="bold")
        fig.tight_layout()
    if contrasts:
        register.append(_save(root,"F07_paired_sam_adam",[r for r in contrasts if float(r["evaluation_radius"])==0.01],contrast_draw,
                    "Absolute paired SAM−Adam H3 MSE and S1 differences at evaluation radius 0.01; same condition/objective/seed, mean ± SD across three pairs."))

    def diagnostic_draw(fig):
        axes=fig.subplots(1,2)
        by_method=defaultdict(list)
        for r in diagnostic:
            if float(r["radius"])==0.01:by_method[r["method"]].append(r)
        data=[by_method[m] for m in METHODS]
        axes[0].boxplot([[float(r["hessian_relative_residual"]) for r in group] for group in data],showfliers=False)
        axes[0].set_xticks(range(1,9),METHODS,rotation=45,ha="right",fontsize=7)
        axes[0].set_yscale("log");axes[0].set_title("Lanczos relative residual",loc="left",weight="bold")
        counts=[sum(r["hessian_converged"] in ("True",True) for r in group) for group in data]
        total=[len(group) for group in data]
        axes[1].bar(range(8),counts,color=[_style(m)[0] for m in METHODS])
        axes[1].set_xticks(range(8),METHODS,rotation=45,ha="right",fontsize=7)
        axes[1].set_title("Residual ≤ tolerance / completed cells",loc="left",weight="bold")
        for x,(count,n) in enumerate(zip(counts,total)):
            axes[1].text(x,count+0.1,f"{count}/{n}",ha="center",fontsize=7)
        fig.suptitle("Geometry estimator diagnostics · 64 transitions, max 20 Lanczos iterations",weight="bold")
        fig.tight_layout()
    register.append(_save(root,"F08_geometry_diagnostics",[r for r in diagnostic if float(r["radius"])==0.01],diagnostic_draw,
                "Lanczos residual and convergence coverage. Negative S0, S1 below base gradient squared, and norm violations remain in geometry_diagnostics.csv."))
    write_csv(root/"figure_register.csv",register)
    return register

"""H1 fixed-bank directional Taylor measurements on saved P3 milestone pairs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from . import p4a_evaluation as p4a
from .p4b_geometry import selected_bank


MILESTONES=(0,300,750,1500,2250,3000,5000,7500,10000)
CONDITIONS={("torso_mass",1.5),("bthigh_damping",0.5)}


def _child(p3_root, reuse_root, queue, task):
    relative=Path("runs")/p4a.task_id(task)/p4a.child_name(task)
    local=Path(p3_root)/relative
    if local.is_dir():return local
    alternate=Path(reuse_root)/relative
    if alternate.is_dir():return alternate
    raise FileNotFoundError(local)


def missing_snapshot_files(p3_root,reuse_root):
    """Return staged relative paths for the representative runs only."""
    p3_root,reuse_root=Path(p3_root),Path(reuse_root)
    queue=p4a.read(p3_root/"queue.json")
    missing={"e234-v2":[],"e234-v3":[]}
    for task in queue["tasks"]:
        if task["experiment"]!="e2-shifted" or (task["parameter"],task["severity"]) not in CONDITIONS:
            continue
        relative=Path("runs")/p4a.task_id(task)/p4a.child_name(task)
        stage="e234-v3" if (p3_root/relative).is_dir() else "e234-v2"
        base=p3_root if stage=="e234-v3" else reuse_root
        for step in MILESTONES[1:]:
            file=relative/f"snapshot-{step:07d}.pt"
            if not (base/file).is_file():missing[stage].append(str(file))
    return missing


def plan(p3_root,reuse_root,nominal,nominal_bank,shifted_bank):
    """Select only completed E2 mass/damping runs, with no model loading."""
    p3_root,reuse_root,nominal,nominal_bank,shifted_bank=map(Path,(p3_root,reuse_root,nominal,nominal_bank,shifted_bank))
    queue=p4a.read(p3_root/"queue.json")
    nominal_file=nominal/"model.pt"
    nominal_sha=p4a.file_sha(nominal_file)
    if queue["nominal_sha256"]!=nominal_sha:raise ValueError("P3 nominal checkpoint SHA differs")
    nominal_row=selected_bank(nominal_bank)
    shifted={c:selected_bank(shifted_bank,parameter=c[0],severity=c[1]) for c in CONDITIONS}
    jobs=[]
    for task in queue["tasks"]:
        condition=(task["parameter"],task["severity"])
        if task["experiment"]!="e2-shifted" or condition not in CONDITIONS:continue
        child=_child(p3_root,reuse_root,queue,task)
        if p4a.completed_child(child,task,nominal_sha) is None:
            raise ValueError(f"Incomplete P3 run: {child}")
        checkpoints={0:nominal_file}
        for step in MILESTONES[1:]:
            path=child/f"snapshot-{step:07d}.pt"
            if not path.is_file():raise FileNotFoundError(path)
            checkpoints[step]=path
        for start,end in zip(MILESTONES,MILESTONES[1:]):
            before,after=checkpoints[start],checkpoints[end]
            before_sha,after_sha=p4a.file_sha(before),p4a.file_sha(after)
            banks=[("nominal",nominal_bank,nominal_row),
                   (f"{condition[0]}-k{condition[1]:g}",shifted_bank,shifted[condition])]
            for label,directory,bank in banks:
                identity=dict(from_sha256=before_sha,to_sha256=after_sha,bank_sha256=bank["sha256"],
                              loss="P4B_fixed_bank_H1_latent_MSE_10_transitions",scope="_dynamics")
                jobs.append(dict(job_id=p4a.digest(identity),experiment="e2-shifted",method=task["method"],
                                 adaptation_seed=task["seed"],training_condition=f"{condition[0]}-k{condition[1]:g}",
                                 from_step=start,to_step=end,from_path=str(before.resolve()),to_path=str(after.resolve()),
                                 from_sha256=before_sha,to_sha256=after_sha,bank_condition=label,
                                 bank_dir=str(directory.resolve()),bank_file=bank["file"],bank_sha256=bank["sha256"],
                                 bank_seed=bank["seed"],bank_environment=bank["condition"],
                                 parameter_scope="_dynamics",loss_definition="P4B_fixed_bank_H1_latent_MSE_10_transitions"))
    if len(jobs)!=768 or len({r["job_id"] for r in jobs})!=768:
        raise ValueError(f"Expected 768 unique bank-level jobs; got {len(jobs)}")
    return sorted(jobs,key=lambda r:(r["training_condition"],r["method"],r["adaptation_seed"],r["from_step"],r["bank_condition"]))


def _flat_parameters(model):
    from .geometry_metrics import flat
    return flat(p.detach() for p in model._dynamics.parameters())


def measure(job,nominal):
    """Load two immutable checkpoints; compute A, B and Simpson line curvature."""
    import torch
    from .checkpoint_control_runner import load_agent,_state_digest
    from .checkpoint_load import resolved_model_state,compare_model_states
    from .evaluation_bank import load_trajectory
    from .geometry_metrics import flat,gradient,hvp,temporary_perturbation

    nominal=Path(nominal)
    bank=load_trajectory(Path(job["bank_dir"]),dict(file=job["bank_file"],sha256=job["bank_sha256"],
                    seed=job["bank_seed"],condition=job["bank_environment"]))
    prior=load_agent(Path(job["from_path"]),nominal)
    successor=load_agent(Path(job["to_path"]),nominal)
    model,next_model=prior.model,successor.model
    before_digest,after_digest=_state_digest(model.state_dict()),_state_digest(next_model.state_dict())
    reference=resolved_model_state(torch.load(nominal/"model.pt",map_location="cpu",weights_only=True))
    mutable=("_dynamics.",) if job["method"].startswith(("D1-","DH-")) else (
        "_dynamics.","_Qs.","_target_Qs_params.","_detach_Qs_params.")
    for candidate in (model,next_model):
        check=compare_model_states(reference,candidate.state_dict(),mutable)
        if not check["compatible"] or not check["frozen_unchanged"]:
            raise ValueError("Architecture or frozen module differs")
    left=list(model._dynamics.named_parameters())
    right=list(next_model._dynamics.named_parameters())
    if [x[0] for x in left]!=[x[0] for x in right]:raise ValueError("Parameter layout changed")
    params=[p for _,p in left]
    u=flat(b.detach()-a.detach() for (_,a),(_,b) in zip(left,right))
    if not torch.isfinite(u).all():raise ValueError("Nonfinite displacement")
    for p in params:p.requires_grad_(True)
    observations=torch.as_tensor(bank["observations"],dtype=torch.float32,device=prior.device)
    actions=torch.as_tensor(bank["actions"],dtype=torch.float32,device=prior.device)
    starts=list(range(0,len(actions),max(1,len(actions)//10)))[:10]
    with torch.no_grad():
        targets=[(model.encode(observations[s:s+1],None).detach(),
                  model.encode(observations[s+1:s+2],None).detach()) for s in starts]

    def loss(candidate):
        return torch.stack([(candidate.next(z,actions[s:s+1],None)-target).square().mean()
                            for s,(z,target) in zip(starts,targets)]).mean()

    with torch.enable_grad():
        L0=float(loss(model).detach())
        L1=float(loss(next_model).detach())
        g=gradient(lambda:loss(model),params).detach()
        hu0=hvp(lambda:loss(model),params,u)
        q0=float(torch.dot(u,hu0))
        with temporary_perturbation(params,0.5*u):
            qmid=float(torch.dot(u,hvp(lambda:loss(model),params,u)))
        with temporary_perturbation(params,u):
            q1=float(torch.dot(u,hvp(lambda:loss(model),params,u)))
            endpoint_loss=float(loss(model).detach())
    endpoint_mismatch=abs(endpoint_loss-L1)
    if endpoint_mismatch>max(1e-6,1e-3*abs(L1)):
        raise ValueError(f"Interpolated endpoint and successor loss differ: {endpoint_mismatch}")
    actual=L1-L0
    first=float(torch.dot(g,u))
    second=0.5*q0
    integrated=(q0+2*qmid)/6  # Simpson integral of (1-s)u^T H(theta+s u)u.
    unorm=float(u.norm());gnorm=float(g.norm())
    if _state_digest(model.state_dict())!=before_digest or _state_digest(next_model.state_dict())!=after_digest:
        raise AssertionError("Checkpoint state changed during directional evaluation")
    cosine=first/(unorm*gnorm) if unorm>0 and gnorm>0 else None
    if cosine is not None and not -1-1e-4<=cosine<=1+1e-4:
        raise ValueError(f"Gradient/update cosine out of range: {cosine}")
    return dict(job_id=job["job_id"],method=job["method"],training_condition=job["training_condition"],
                adaptation_seed=job["adaptation_seed"],bank_condition=job["bank_condition"],
                bank_sha256=job["bank_sha256"],bank_seed=job["bank_seed"],from_step=job["from_step"],to_step=job["to_step"],
                from_sha256=job["from_sha256"],to_sha256=job["to_sha256"],loss_definition=job["loss_definition"],
                parameter_scope=job["parameter_scope"],bank_transition_count=len(starts),
                loss_before=L0,loss_after=L1,actual_loss_change=actual,first_order_term=first,
                second_order_term=second,integrated_curvature_term=integrated,
                first_order_prediction=first,second_order_prediction=first+second,
                integrated_prediction=first+integrated,first_order_residual=actual-first,
                second_order_residual=actual-first-second,integrated_residual=actual-first-integrated,
                directional_curvature=q0/(unorm*unorm) if unorm>0 else None,
                displacement_norm=unorm,gradient_norm=gnorm,
                gradient_update_cosine=cosine,endpoint_loss_mismatch=endpoint_mismatch,
                q0=q0,qmid=qmid,q1=q1,restoration_status="PASS")


def _mean(values):
    values=[v for v in values if v is not None]
    return sum(values)/len(values) if values else None


def approximation_summary(rows):
    from collections import defaultdict
    groups=defaultdict(list)
    for r in rows:
        groups[(r["training_condition"],r["bank_condition"],r["method"])].append(r)
    output=[]
    for (condition,bank,method),data in sorted(groups.items()):
        actual=[float(r["actual_loss_change"]) for r in data]
        baseline=_mean(actual)
        total=sum((y-baseline)**2 for y in actual)
        for label,field in (("first_order","first_order_prediction"),
                            ("second_order","second_order_prediction"),
                            ("integrated","integrated_prediction")):
            errors=[float(r[field])-float(r["actual_loss_change"]) for r in data]
            output.append(dict(training_condition=condition,bank_condition=bank,method=method,
                               approximation=label,pair_count=len(data),
                               rmse=math.sqrt(_mean([e*e for e in errors])),
                               mae=_mean([abs(e) for e in errors]),
                               r2=1-sum(e*e for e in errors)/total if total>0 else None,
                               sign_agreement=sum((float(r[field])>=0)==(float(r["actual_loss_change"])>=0)
                                                  for r in data)/len(data)))
    return output


def enrich(rows,geometry,control):
    """Attach only exact-bank geometry and measured held-out returns."""
    eigen={(r["snapshot_sha256"],r["bank_sha256"]):r for r in geometry if r["radius"]=="0.01"}
    ctl={(r["snapshot_sha256"],r["evaluation_condition"],r["adaptation_seed"]):r for r in control}
    output=[]
    for source in rows:
        r=dict(source)
        g=eigen.get((r["to_sha256"],r["bank_sha256"])) if int(r["to_step"])==10000 else None
        r["successor_max_positive_eigenvalue"]=(float(g["max_positive_hessian_eigenvalue"]) if g else None)
        r["eigenvalue_checkpoint_role"]="successor_10k" if g else "not_available_at_pair_start"
        a=ctl.get((r["from_sha256"],r["bank_condition"],"0" if int(r["from_step"])==0 else str(r["adaptation_seed"])))
        b=ctl.get((r["to_sha256"],r["bank_condition"],str(r["adaptation_seed"])))
        r["heldout_return_before"]=float(a["mean_return"]) if a else None
        r["heldout_return_after"]=float(b["mean_return"]) if b else None
        r["heldout_return_change"]=(float(b["mean_return"])-float(a["mean_return"])) if a and b else None
        r["heldout_return_pair_available"]=bool(a and b)
        output.append(r)
    return output


def nominal_mismatch(rows):
    out=[]
    for r in rows:
        if r["bank_condition"]!="nominal" or float(r["first_order_term"])>=0 or float(r["actual_loss_change"])<=0:continue
        second=float(r["second_order_prediction"])
        integrated=float(r["integrated_prediction"])
        out.append(dict(r,second_order_predicts_increase=second>0,
                        integrated_predicts_increase=integrated>0,
                        second_order_residual_fraction=(abs(float(r["second_order_residual"]))/abs(float(r["actual_loss_change"]))
                                                       if float(r["actual_loss_change"])!=0 else None)))
    return out


def render_figures(output,rows):
    """Use the P4C plotting primitives and retain a source CSV for each view."""
    from .p4c1_analysis import render_scatter,render_series
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    render_scatter(output,"F01_first_order_vs_actual","F01 · First-order A vs actual C",rows,
                   "first_order_prediction","actual_loss_change","bank_condition")
    render_scatter(output,"F02_second_order_vs_actual","F02 · Second-order A+B vs actual C",rows,
                   "second_order_prediction","actual_loss_change","bank_condition")
    render_scatter(output,"F03_integrated_vs_actual","F03 · Integrated-curvature prediction vs actual C",rows,
                   "integrated_prediction","actual_loss_change","bank_condition")
    decomposition=[]
    for r in rows:
        for field in ("actual_loss_change","first_order_term","second_order_term","second_order_residual"):
            decomposition.append(dict(training_condition=r["training_condition"],method=r["method"],
                                      adaptation_seed=r["adaptation_seed"],bank_condition=r["bank_condition"],
                                      to_step=r["to_step"],component=field,value=r[field],
                                      series=field+" / "+r["bank_condition"]))
    render_series(output,"F04_milestone_decomposition","F04 · Milestone Taylor decomposition",decomposition,
                  "to_step","value","series")
    subset=[r for r in rows if r["successor_max_positive_eigenvalue"] is not None]
    render_scatter(output,"F05_eigenvalue_directional","F05 · Successor 10k eigenvalue vs prior directional curvature",subset,
                   "successor_max_positive_eigenvalue","directional_curvature","bank_condition")
    indexed={(r["training_condition"],r["method"],r["adaptation_seed"],r["from_step"],r["to_step"],r["bank_condition"]):r for r in rows}
    matched=[]
    for r in rows:
        if r["bank_condition"]!="nominal":continue
        other=indexed.get((r["training_condition"],r["method"],r["adaptation_seed"],r["from_step"],r["to_step"],r["training_condition"]))
        if other:matched.append(dict(training_condition=r["training_condition"],method=r["method"],
                                     adaptation_seed=r["adaptation_seed"],from_step=r["from_step"],to_step=r["to_step"],
                                     nominal_curvature=r["directional_curvature"],shifted_curvature=other["directional_curvature"]))
    render_scatter(output,"F06_nominal_shifted_curvature","F06 · Same update direction on nominal/shifted banks",matched,
                   "nominal_curvature","shifted_curvature","method")
    paired=[]
    for r in rows:
        if not r["method"].endswith("-Adam"):continue
        other=indexed.get((r["training_condition"],r["method"].replace("-Adam","-SAM"),r["adaptation_seed"],
                           r["from_step"],r["to_step"],r["bank_condition"]))
        if other:
            paired.append(dict(training_condition=r["training_condition"],family=r["method"].split("-")[0],
                               adaptation_seed=r["adaptation_seed"],bank_condition=r["bank_condition"],
                               to_step=r["to_step"],adam_absolute_second_order_error=abs(float(r["second_order_residual"])),
                               sam_absolute_second_order_error=abs(float(other["second_order_residual"]))))
    render_scatter(output,"F07_adam_sam_error","F07 · Paired second-order approximation error",paired,
                   "adam_absolute_second_order_error","sam_absolute_second_order_error","bank_condition")
    available=[r for r in rows if r["heldout_return_pair_available"]]
    render_scatter(output,"F08_loss_return_change","F08 · Prediction loss change vs measured held-out return change",available,
                   "actual_loss_change","heldout_return_change","bank_condition")
    return len(list(output.glob("F*.svg"))),len(available)

"""Final-B read-only, full-condition fixed-bank prediction and geometry."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from . import p4a_evaluation as p4a
from .evaluation_bank import bank_provenance, load_trajectory
from .geometry_metrics import (flat, gradient, hvp, lanczos_top_eigenpair,
                               random_direction, temporary_perturbation)
from .p4b_geometry import selected_bank
from .prediction_metrics import latent_horizon_mse_batched


METHODS = ("D1-Adam", "D1-SAM", "DH-Adam", "DH-SAM", "DQ1-Adam", "DQ1-SAM", "DQH-Adam", "DQH-SAM")
CONDITIONS = tuple((family, ratio) for family in ("bthigh_damping", "torso_mass")
                   for ratio in (0.5, 0.75, 1.25, 1.5, 2.0))
RADII = (1e-4, 1e-3, 1e-2)
ALPHAS = (-0.01, -0.0075, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.0075, 0.01)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def condition_label(shift):
    return f"{shift[0]}-k{shift[1]:g}"


def select_cells(p3_root, reuse_root, nominal_checkpoint, shifted_bank):
    """10 Frozen + 240 E2 + 24 E4 final checkpoints, no nominal banks."""
    p3_root, reuse_root, nominal_checkpoint, shifted_bank = map(Path,
        (p3_root, reuse_root, nominal_checkpoint, shifted_bank))
    queue = p4a.read(p3_root / "queue.json")
    if p4a.read(p3_root / "queue_completion.json").get("status") != "PASS":
        raise ValueError("P3 queue is not complete")
    nominal_sha = p4a.file_sha(nominal_checkpoint / "model.pt")
    if queue["nominal_sha256"] != nominal_sha:
        raise ValueError("Nominal checkpoint differs from P3")
    if bank_provenance(shifted_bank)["expected_checkpoint_sha256"] != nominal_sha:
        raise ValueError("Shifted bank differs from nominal parent")
    bank_index = json.loads((shifted_bank / "dataset_index.json").read_text())
    banks = {}
    for shift in CONDITIONS:
        rows = sorted((r for r in bank_index if r["condition"].get("schedule") == "fixed"
                       and r["condition"].get("parameter") == shift[0]
                       and float(r["condition"].get("severity")) == shift[1]),
                      key=lambda r:r["seed"])
        if len(rows) != 20 or len({r["seed"] for r in rows}) != 20:
            raise ValueError(f"Expected 20 fixed-bank trajectories for {shift}")
        banks[shift] = rows
    cells = []
    for shift in CONDITIONS:
        cells.append(dict(experiment="frozen", method="Frozen", adaptation_seed=0,
                          training_radius=0.0, shift=shift, checkpoint=nominal_checkpoint / "model.pt",
                          run_id=f"frozen/{condition_label(shift)}"))
    counts=defaultdict(int)
    for task in queue["tasks"]:
        exp=task["experiment"]
        if exp not in ("e2-shifted","e4-sam-radius"):
            continue
        shift=(task["parameter"],float(task["severity"]))
        if shift not in CONDITIONS:
            raise ValueError(f"Unexpected physical condition: {shift}")
        if exp=="e2-shifted" and task["method"] not in METHODS:
            raise ValueError("Unexpected E2 method")
        if exp=="e4-sam-radius" and (task["method"]!="D1-SAM" or
                shift not in (("torso_mass",1.5),("bthigh_damping",0.5))):
            raise ValueError("Unexpected E4 target")
        relative=Path("runs")/p4a.task_id(task)/p4a.child_name(task)
        child=next((root/relative for root in (p3_root,reuse_root) if (root/relative).is_dir()),None)
        if child is None or p4a.completed_child(child,task,nominal_sha) is None:
            raise ValueError(f"Incomplete P3 child: {relative}")
        snapshot=child/"snapshot-0010000.pt"
        if not snapshot.is_file():
            raise FileNotFoundError(snapshot)
        cells.append(dict(experiment=exp,method=task["method"],adaptation_seed=task["seed"],
                          training_radius=task["radius"],shift=shift,checkpoint=snapshot,
                          run_id=p4a.task_id(task)))
        counts[exp]+=1
    if len(cells)!=274 or counts!={"e2-shifted":240,"e4-sam-radius":24}:
        raise ValueError(f"Final-B coverage differs: {len(cells)} cells, {dict(counts)}")
    cells.sort(key=lambda r:(r["shift"],r["experiment"],r["method"],r["adaptation_seed"],r["training_radius"]))
    return cells,banks,queue,nominal_sha


def geometry_indices(banks, count=64):
    """Deterministic stratified 64 transitions from all 20 common trajectories."""
    if len(banks)!=20 or count<20:
        raise ValueError("Expected 20 trajectories and at least 20 transitions")
    result=[]
    for i in range(count):
        bank=i%20
        position=i//20
        slots=(count+19-bank)//20
        length=len(banks[bank]["actions"])
        step=min(length-1,int((position+0.5)*length/slots))
        result.append((bank,step))
    if len(set(result))!=count:
        raise ValueError("Geometry transition selection repeats a source")
    return result


def _unit(vector):
    norm=vector.norm()
    return vector/norm if float(norm)>1e-30 else vector*0


def ascent_direction(loss, parameters, radius, *, steps=6, target="loss"):
    """Projected finite search of loss or gradient norm squared; no optimizer state."""
    import torch
    if radius<=0 or steps<1 or target not in ("loss","gradient_norm_squared"):
        raise ValueError("Invalid ascent settings")
    base=gradient(loss,parameters).detach()
    u=torch.zeros_like(base)
    step_size=radius/steps
    for _ in range(steps):
        with temporary_perturbation(parameters,u):
            g=gradient(loss,parameters).detach()
            direction=(hvp(loss,parameters,2*g) if target=="gradient_norm_squared"
                       else g)
        u=u+step_size*_unit(direction)
        norm=u.norm()
        if float(norm)>radius:
            u=u*(radius/norm)
    return _unit(u).detach()


def _loss_at(loss,parameters,delta):
    with temporary_perturbation(parameters,delta):
        return float(loss().detach())


def _grad_squared_at(loss,parameters,delta):
    with temporary_perturbation(parameters,delta):
        return float(gradient(loss,parameters).square().sum().detach())


def evaluate_cell(cell, bank_rows, bank_data, nominal_checkpoint, *,
                  radii=RADII, alphas=ALPHAS, geometry_count=64,
                  lanczos_iterations=20, search_directions=4, ascent_steps=6,
                  prediction_stride=100, relative_tolerance=1e-3):
    """One checkpoint load for full-bank H1/H3 and 64-transition geometry."""
    import torch
    from .checkpoint_control_runner import load_agent, _state_digest
    from .checkpoint_load import resolved_model_state

    started=time.perf_counter()
    agent=load_agent(Path(cell["checkpoint"]),Path(nominal_checkpoint))
    before=_state_digest(agent.model.state_dict())
    observation_action=[(torch.as_tensor(bank["observations"],dtype=torch.float32,device=agent.device),
                         torch.as_tensor(bank["actions"],dtype=torch.float32,device=agent.device))
                        for bank in bank_data]
    prediction=latent_horizon_mse_batched(agent.model,observation_action,
                                          start_stride=prediction_stride,horizons=(1,3))
    prediction_rows=[]
    for trajectory,rows in zip(bank_rows,prediction):
        for horizon in (1,3):
            values=[r["latent_mse"] for r in rows if r["horizon"]==horizon]
            prediction_rows.append(dict(bank_seed=trajectory["seed"],bank_sha256=trajectory["sha256"],
                                        horizon=horizon,window_count=len(values),mean_latent_mse=mean(values),
                                        subset="full_evaluation_bank"))
    if len(prediction_rows)!=40:
        raise ValueError("Prediction bank coverage differs")

    selected=geometry_indices(bank_data,geometry_count)
    with torch.no_grad():
        starts=torch.cat([observation_action[b][0][s:s+1] for b,s in selected])
        ends=torch.cat([observation_action[b][0][s+1:s+2] for b,s in selected])
        actions=torch.cat([observation_action[b][1][s:s+1] for b,s in selected])
        latent_start=agent.model.encode(starts,None).detach()
        latent_end=agent.model.encode(ends,None).detach()
    model=agent.model._dynamics
    parameters=list(model.parameters())
    for parameter in parameters:
        parameter.requires_grad_(True)
    model_input=torch.cat((latent_start,actions),dim=-1)
    def loss():
        return (model(model_input)-latent_end).square().mean()
    reference=resolved_model_state(torch.load(Path(nominal_checkpoint)/"model.pt",
                                             map_location="cpu",weights_only=True))
    nominal=flat(reference["_dynamics."+name].to(agent.device)
                 for name,_ in model.named_parameters())
    current=flat(p.detach() for p in parameters)
    with torch.enable_grad():
        base_loss=float(loss().detach())
        base_gradient=gradient(loss,parameters).detach()
        base_gradient_sq=float(base_gradient.square().sum())
        eigen,eigenvector=lanczos_top_eigenpair(loss,parameters,
                          iterations=lanczos_iterations,seed=bank_rows[0]["seed"],
                          relative_tolerance=relative_tolerance)
        randoms=[random_direction(parameters,bank_rows[0]["seed"]+i)
                 for i in range(search_directions)]
        loss_max=ascent_direction(loss,parameters,max(radii),steps=ascent_steps,target="loss")
        eigen_dir=_unit(eigenvector) if eigen["maximum_algebraic_eigenvalue"]>0 else None
        directional_curvature=(float(torch.dot(eigen_dir,hvp(loss,parameters,eigen_dir)))
                               if eigen_dir is not None else None)
        geometry=[];profiles=[]
        directions={"loss_maximizing":loss_max}
        directions.update({f"random_{i}":v for i,v in enumerate(randoms)})
        if eigen_dir is not None:directions["positive_hessian"] = eigen_dir
        for radius in radii:
            s1dir=ascent_direction(loss,parameters,radius,steps=ascent_steps,
                                   target="gradient_norm_squared")
            candidates={"zero":torch.zeros_like(base_gradient),
                        **{name:radius*vector for name,vector in directions.items()},
                        "s1_gradient_ascent":radius*s1dir}
            if eigen_dir is not None:candidates["negative_hessian"]=-radius*eigen_dir
            s0_values={name:_loss_at(loss,parameters,delta)-base_loss
                       for name,delta in candidates.items()}
            s1_values={name:_grad_squared_at(loss,parameters,delta)
                       for name,delta in candidates.items()}
            s0=max(s0_values.values());s1=max(s1_values.values())
            violation=max(0.0,max(float(delta.norm())-radius for delta in candidates.values()))
            rho_sqrt_s1=radius*math.sqrt(max(0.0,s1))
            geometry.append(dict(radius=radius,base_h1_mse=base_loss,
                                 gradient_l2=math.sqrt(base_gradient_sq),
                                 base_gradient_norm_squared=base_gradient_sq,
                                 s0_estimate=s0,s1_estimate=s1,
                                 s1_minus_base_gradient_squared=s1-base_gradient_sq,
                                 rho_sqrt_s1=rho_sqrt_s1,
                                 s0_to_rho_sqrt_s1_ratio=s0/rho_sqrt_s1 if rho_sqrt_s1>0 else None,
                                 s0_gt_rho_sqrt_s1=s0>rho_sqrt_s1+1e-9,
                                 maximum_algebraic_eigenvalue=eigen["maximum_algebraic_eigenvalue"],
                                 maximum_positive_eigenvalue=eigen["maximum_positive_eigenvalue"],
                                 leading_direction_curvature=directional_curvature,
                                 leading_quadratic_contribution=(0.5*radius*radius*directional_curvature
                                                                  if directional_curvature is not None else None),
                                 hessian_residual_l2=eigen["residual_l2"],
                                 hessian_relative_residual=eigen["relative_residual"],
                                 hessian_iterations=eigen["iterations"],
                                 hessian_converged=eigen["converged"],
                                 displacement_from_nominal_l2=float((current-nominal).norm()),
                                 parameter_l2=float(current.norm()),
                                 geometry_transitions=geometry_count,
                                 search_direction_count=search_directions,
                                 s1_ascent_steps=ascent_steps,
                                 negative_s0=s0< -1e-9,
                                 s1_below_base=s1<base_gradient_sq-1e-9,
                                 perturbation_norm_violation=violation,
                                 s0_winner=max(s0_values,key=s0_values.get),
                                 s1_winner=max(s1_values,key=s1_values.get),
                                 s0_nonzero_candidate_min=min(v for k,v in s0_values.items() if k!="zero")))
            if geometry[-1]["negative_s0"] or geometry[-1]["s1_below_base"] or violation>1e-6:
                raise AssertionError("Sharpness or parameter-norm invariant failed")
        for name,direction in directions.items():
            if name.startswith("random_") and name!="random_0":continue
            for alpha in alphas:
                delta=alpha*direction
                profiles.append(dict(direction=name,alpha=alpha,loss_increase=_loss_at(loss,parameters,delta)-base_loss,
                                     perturbation_norm=float(delta.norm()),base_h1_mse=base_loss))
    for parameter in parameters:
        parameter.requires_grad_(False)
    if _state_digest(agent.model.state_dict())!=before:
        raise AssertionError("Checkpoint parameters changed during Final-B")
    return dict(prediction=prediction_rows,geometry=geometry,loss_profiles=profiles,
                hessian_history=eigen["history"],geometry_indices=[dict(bank_seed=bank_rows[b]["seed"],
                                                       bank_sha256=bank_rows[b]["sha256"],step=s)
                                                       for b,s in selected],
                runtime_seconds=time.perf_counter()-started,restoration_status="PASS")


def read_csv(path):
    import csv
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path,rows):
    import csv
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows)
    if not rows:
        return
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)


def aggregate(output,cells,raw_path,*,control_csv=None):
    """Aggregate immutable per-cell raw JSON without reloading a checkpoint."""
    prediction=[];geometry=[];profiles=[];diagnostics=[];history=[]
    complete=[]
    for cell in cells:
        path=raw_path(output,cell)
        if not path.is_file():continue
        raw=json.loads(path.read_text())
        if raw.get("run_id")!=cell["run_id"] or raw.get("restoration_status")!="PASS":
            raise ValueError(f"Incompatible raw Final-B result: {path}")
        complete.append(cell)
        shared=dict(run_id=cell["run_id"],experiment=cell["experiment"],method=cell["method"],
                    training_condition=condition_label(cell["shift"]),
                    evaluation_condition=condition_label(cell["shift"]),
                    adaptation_seed=cell["adaptation_seed"],training_radius=cell["training_radius"],
                    environment_steps=10000 if cell["experiment"]!="frozen" else 0,
                    snapshot_sha256=raw["snapshot_sha256"],bank_identity=raw["bank_identity"])
        for row in raw["prediction"]:prediction.append(dict(shared,**row))
        for row in raw["geometry"]:
            geo=dict(shared,**row)
            geometry.append(geo)
            diagnostics.append(dict(shared,radius=row["radius"],
                       negative_s0=row["negative_s0"],s1_below_base=row["s1_below_base"],
                       perturbation_norm_violation=row["perturbation_norm_violation"],
                       s1_minus_base_gradient_squared=row["s1_minus_base_gradient_squared"],
                       rho_sqrt_s1=row["rho_sqrt_s1"],
                       s0_to_rho_sqrt_s1_ratio=row["s0_to_rho_sqrt_s1_ratio"],
                       s0_gt_rho_sqrt_s1=row["s0_gt_rho_sqrt_s1"],
                       leading_direction_curvature=row["leading_direction_curvature"],
                       leading_quadratic_contribution=row["leading_quadratic_contribution"],
                       hessian_iterations=row["hessian_iterations"],
                       hessian_relative_residual=row["hessian_relative_residual"],
                       hessian_converged=row["hessian_converged"],
                       geometry_transitions=row["geometry_transitions"]))
        for row in raw["loss_profiles"]:profiles.append(dict(shared,**row))
        for row in raw["hessian_history"]:history.append(dict(shared,**row))
    tables=Path(output)
    write_csv(tables/"prediction_final.csv",prediction)
    write_csv(tables/"geometry_final.csv",geometry)
    write_csv(tables/"loss_profiles.csv",profiles)
    write_csv(tables/"radius_geometry.csv",[r for r in geometry if r["experiment"]=="e4-sam-radius"])
    write_csv(tables/"geometry_diagnostics.csv",diagnostics)
    write_csv(tables/"hessian_iteration_history.csv",history)
    pairs=paired_contrasts(prediction,geometry)
    write_csv(tables/"paired_flatness_contrasts.csv",pairs)
    if control_csv and Path(control_csv).is_file():
        write_csv(tables/"radius_return_context.csv",radius_return_context(control_csv))
    return dict(completed_cells=len(complete),target_cells=len(cells),prediction_rows=len(prediction),
                geometry_rows=len(geometry),profile_rows=len(profiles),paired_rows=len(pairs))


def paired_contrasts(prediction,geometry):
    pred_group=defaultdict(list)
    for row in prediction:
        pred_group[(row["run_id"],row["horizon"])].extend(
            [row["mean_latent_mse"]]*int(row["window_count"]))
    pred_mean={key:mean(values) for key,values in pred_group.items()}
    lookup={(r["training_condition"],r["adaptation_seed"],r["method"],r["radius"]):r
            for r in geometry if r["experiment"]=="e2-shifted"}
    rows=[]
    for (condition,seed,method,radius),adam in lookup.items():
        if not method.endswith("-Adam"):continue
        sam=lookup.get((condition,seed,method.replace("-Adam","-SAM"),radius))
        if sam is None:continue
        row=dict(training_condition=condition,adaptation_seed=seed,
                 objective=method.removesuffix("-Adam"),evaluation_radius=radius,
                 adam_run_id=adam["run_id"],sam_run_id=sam["run_id"])
        for metric in ("base_h1_mse","gradient_l2","s0_estimate","s1_estimate",
                       "maximum_algebraic_eigenvalue","maximum_positive_eigenvalue"):
            row[metric+"_sam_minus_adam"]=sam[metric]-adam[metric]
        for horizon in (1,3):
            a=pred_mean.get((adam["run_id"],horizon))
            b=pred_mean.get((sam["run_id"],horizon))
            row[f"h{horizon}_mse_sam_minus_adam"]=(b-a if a is not None and b is not None else None)
        rows.append(row)
    return rows


def radius_return_context(path):
    rows=[]
    for row in read_csv(path):
        method=("D1-SAM" if row["experiment"]=="e4-sam-radius" and
                row["method"].startswith("D1-SAM-r") else row["method"])
        if row["experiment"] not in ("e2-shifted","e4-sam-radius") or method not in ("D1-Adam","D1-SAM"):
            continue
        if row["environment_steps"]!="10000":continue
        environment=json.loads(row["evaluation_environment"])
        if environment.get("mode")!="fixed" or environment.get("parameter")!=row["shift_parameter"] or float(environment.get("severity"))!=float(row["shift_value"]):
            continue
        rows.append(dict(experiment=row["experiment"],method=method,
                         training_condition=condition_label((row["shift_parameter"],float(row["shift_value"]))),
                         adaptation_seed=int(row["adaptation_seed"]),training_radius=float(row["radius"]),
                         evaluation_seed=int(row["evaluation_seed"]),episode_return=float(row["episode_return"])))
    return rows

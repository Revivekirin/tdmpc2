"""Matched-action, finite-horizon value robustness on immutable Final-B banks."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import final_b_evaluation as fb
from . import p4a_evaluation as p4a
from .checkpoint_control_runner import _state_digest, load_agent
from .geometry_metrics import random_direction, temporary_perturbation

RADII = (0.0, 1e-4, 1e-3, 1e-2)
DIRECTIONS = ("random_0", "loss_maximizing")
HORIZON = 3
STRIDE = 100


def load_bank(directory, row):
    """The reward must come from the same hashed trajectory as observations/actions."""
    import numpy as np
    from .evaluation_bank import load_trajectory

    bank = load_trajectory(Path(directory), row)
    with np.load(Path(directory) / row["file"], allow_pickle=False) as data:
        reward = data["rewards"].copy()
    if len(reward) != len(bank["actions"]) or not np.isfinite(reward).all():
        raise ValueError("Matched reference rewards are missing or misaligned")
    bank["rewards"] = reward
    return bank


def window_starts(bank, *, horizon=HORIZON, stride=STRIDE):
    if horizon < 1 or stride < 1 or len(bank["actions"]) < horizon:
        raise ValueError("Invalid reference window")
    return list(range(0, len(bank["actions"]) - horizon + 1, stride))


def fixed_action_values(model, cfg, banks, *, discount, horizon=HORIZON, stride=STRIDE):
    """Model rewards on recorded actions; no bootstrapped Q or sampled continuation."""
    import numpy as np
    import torch
    from common.math import two_hot_inv

    if not 0 < discount <= 1:
        raise ValueError("Invalid discount")
    device = next(model.parameters()).device
    result = []
    with torch.no_grad():
        for bank in banks:
            starts = window_starts(bank, horizon=horizon, stride=stride)
            actual = np.array([sum(discount**h * float(bank["rewards"][s+h])
                                   for h in range(horizon)) for s in starts])
            observations = torch.as_tensor(bank["observations"][starts], dtype=torch.float32, device=device)
            z = model.encode(observations, None)
            predicted = torch.zeros(len(starts), device=device)
            for h in range(horizon):
                actions = torch.as_tensor(bank["actions"][[s+h for s in starts]],
                                          dtype=torch.float32, device=device)
                reward = two_hot_inv(model.reward(z, actions, None), cfg).reshape(-1)
                predicted += discount**h * reward
                if h < horizon-1:
                    z = model.next(z, actions, None)
            values = predicted.detach().cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite model value")
            result.append((starts, values, actual))
    return result


def _geometry_loss(agent, banks, indices):
    import torch
    pairs = [(torch.as_tensor(b["observations"],dtype=torch.float32,device=agent.device),
              torch.as_tensor(b["actions"],dtype=torch.float32,device=agent.device)) for b in banks]
    with torch.no_grad():
        initial=torch.cat([pairs[i][0][s:s+1] for i,s in indices])
        target=torch.cat([pairs[i][0][s+1:s+2] for i,s in indices])
        action=torch.cat([pairs[i][1][s:s+1] for i,s in indices])
        z=agent.model.encode(initial,None).detach()
        zn=agent.model.encode(target,None).detach()
    x=torch.cat((z,action),dim=-1)
    return lambda:(agent.model._dynamics(x)-zn).square().mean()


def direction_from_final_b(agent, banks, bank_rows, final_b_raw):
    """Regenerate Final-B's two deterministic directions and verify its saved profile."""
    import torch
    if final_b_raw.get("restoration_status")!="PASS":
        raise ValueError("Final-B cell was not restored")
    recorded=final_b_raw["geometry_indices"]
    sha_to_index={r["sha256"]:i for i,r in enumerate(bank_rows)}
    indices=[]
    for item in recorded:
        i=sha_to_index[item["bank_sha256"]]
        if bank_rows[i]["seed"]!=item["bank_seed"]:
            raise ValueError("Final-B bank seed changed")
        indices.append((i,int(item["step"])))
    if indices!=fb.geometry_indices(banks, len(indices)):
        raise ValueError("Final-B geometry subset changed")
    loss=_geometry_loss(agent,banks,indices)
    parameters=list(agent.model._dynamics.parameters())
    for p in parameters:p.requires_grad_(True)
    with torch.enable_grad():
        base=float(loss().detach())
        random=random_direction(parameters,bank_rows[0]["seed"])
        loss_max=fb.ascent_direction(loss,parameters,0.01,steps=6,target="loss")
        directions={"random_0":random,"loss_maximizing":loss_max}
        for name,vector in directions.items():
            matches=[r for r in final_b_raw["loss_profiles"]
                     if r["direction"]==name and abs(float(r["alpha"])-0.01)<1e-12]
            if len(matches)!=1:
                raise ValueError(f"Missing Final-B profile for {name}")
            with temporary_perturbation(parameters,0.01*vector):
                observed=float(loss().detach())-base
            if not math.isclose(observed,float(matches[0]["loss_increase"]),rel_tol=1e-3,abs_tol=2e-6):
                raise ValueError(f"Final-B direction/profile mismatch: {name}")
    for p in parameters:p.requires_grad_(False)
    return directions,base


def evaluate_cell(cell, bank_rows, banks, nominal_checkpoint, final_b_raw, *, discount=0.995):
    import numpy as np
    agent=load_agent(Path(cell["checkpoint"]),Path(nominal_checkpoint))
    before=_state_digest(agent.model.state_dict())
    directions,base_loss=direction_from_final_b(agent,banks,bank_rows,final_b_raw)
    baseline=fixed_action_values(agent.model,agent.cfg,banks,discount=discount)
    parameters=list(agent.model._dynamics.parameters())
    rows=[]
    for name,vector in directions.items():
        for radius in RADII:
            with temporary_perturbation(parameters,radius*vector):
                estimate=fixed_action_values(agent.model,agent.cfg,banks,discount=discount)
            profile=next((r for r in final_b_raw["loss_profiles"] if r["direction"]==name
                          and abs(float(r["alpha"])-radius)<1e-12),None)
            if profile is None and radius>0:
                # Final-B profile grid includes 1e-2, but its 1e-4/1e-3 values
                # need the identical 64-transition loss evaluated here.
                loss=_geometry_loss(agent,banks,[(next(i for i,b in enumerate(bank_rows)
                    if b["sha256"]==r["bank_sha256"]),int(r["step"]))
                    for r in final_b_raw["geometry_indices"]])
                with temporary_perturbation(parameters,radius*vector):
                    with __import__("torch").no_grad():increase=float(loss())-base_loss
            else:
                increase=float(profile["loss_increase"]) if profile else 0.0
            for bank_row,(starts,prior,actual),(other_starts,perturbed,other_actual) in zip(bank_rows,baseline,estimate):
                if starts!=other_starts or not np.array_equal(actual,other_actual):
                    raise AssertionError("Reference policy/actions/rewards changed")
                rows.append(dict(bank_seed=bank_row["seed"],bank_sha256=bank_row["sha256"],
                                 direction=name,evaluation_radius=radius,window_count=len(starts),
                                 prediction_loss_increase=increase,
                                 original_model_value_mae=float(np.abs(prior-actual).mean()),
                                 perturbed_model_value_mae=float(np.abs(perturbed-actual).mean()),
                                 value_gap_increase=float((np.abs(perturbed-actual)-np.abs(prior-actual)).mean()),
                                 model_value_change_mean=float((perturbed-prior).mean()),
                                 perturbation_norm=float((radius*vector).norm())))
    if _state_digest(agent.model.state_dict())!=before:
        raise AssertionError("Final-C changed model parameters")
    return dict(rows=rows,restoration_status="PASS",reference_definition="matched_recorded_actions_H3_reward_only",
                discount=discount,horizon=HORIZON,stride=STRIDE)


def aggregate(output,cells,raw_path,final_b_output):
    rows=[];done=0;theory=[]
    for cell in cells:
        source=raw_path(output,cell)
        if not source.is_file():continue
        record=json.loads(source.read_text())
        if record.get("restoration_status")!="PASS" or record.get("run_id")!=cell["run_id"]:
            raise ValueError("Invalid Final-C raw cell")
        done+=1
        for row in record["rows"]:
            rows.append(dict(experiment=cell["experiment"],run_id=cell["run_id"],method=cell["method"],
                             objective=cell["method"].split("-")[0],training_condition=fb.condition_label(cell["shift"]),
                             adaptation_seed=cell["adaptation_seed"],training_radius=cell["training_radius"],
                             **row))
        bpath=Path(final_b_output)/"raw"/(fb.digest(cell["run_id"])+".json")
        if record.get("final_b_raw_sha256")!=p4a.file_sha(bpath):
            raise ValueError("Final-B raw input changed after Final-C evaluation")
        b=json.loads(bpath.read_text())
        for g in b["geometry"]:
            for direction in DIRECTIONS:
                if float(g["radius"]) not in RADII:continue
                theory.append(dict(run_id=cell["run_id"],method=cell["method"],
                                   condition=fb.condition_label(cell["shift"]),
                                   adaptation_seed=cell["adaptation_seed"],direction=direction,
                                   radius=g["radius"],base_h1_mse=g["base_h1_mse"],
                                   finite_search_s0=g["s0_estimate"],finite_search_s1=g["s1_estimate"],
                                   rho_sqrt_s1=g["rho_sqrt_s1"],
                                   empirical_s0_le_rho_sqrt_s1=not g["s0_gt_rho_sqrt_s1"],
                                   population_sharpness_certified=False,
                                   uniform_value_lipschitz_certified=False,
                                   value_bound_status="UNCOMPUTED_UNCERTIFIED_CONSTANTS"))
    fb.write_csv(Path(output)/"value_robustness_by_bank.csv",rows)
    groups=defaultdict(list)
    for r in rows:
        key=(r["run_id"],r["experiment"],r["method"],r["training_condition"],r["adaptation_seed"],
             r["training_radius"],r["direction"],r["evaluation_radius"])
        groups[key].append(r)
    summary=[]
    for key,items in groups.items():
        weight=sum(x["window_count"] for x in items)
        value=lambda field:sum(x[field]*x["window_count"] for x in items)/weight
        summary.append(dict(zip(("run_id","experiment","method","training_condition","adaptation_seed",
                                 "training_radius","direction","evaluation_radius"),key),
                            bank_count=len(items),window_count=weight,
                            prediction_loss_increase=value("prediction_loss_increase"),
                            original_model_value_mae=value("original_model_value_mae"),
                            perturbed_model_value_mae=value("perturbed_model_value_mae"),
                            value_gap_increase=value("value_gap_increase")))
    observed={(r["run_id"],r["direction"],float(r["evaluation_radius"])):r for r in summary}
    for row in theory:
        match=observed[(row["run_id"],row["direction"],float(row["radius"]))]
        row["observed_absolute_value_gap"]=match["perturbed_model_value_mae"]
        row["observed_value_gap_increase"]=match["value_gap_increase"]
        row["observed_h1_loss_increase"]=match["prediction_loss_increase"]
    fb.write_csv(Path(output)/"theory_diagnostics.csv",theory)
    fb.write_csv(Path(output)/"value_robustness.csv",summary)
    pairs=[]
    lookup={(r["method"],r["training_condition"],r["adaptation_seed"],r["direction"],r["evaluation_radius"]):r
            for r in summary if r["experiment"]=="e2-shifted"}
    for key,adam in lookup.items():
        method,condition,seed,direction,radius=key
        if not method.endswith("-Adam"):continue
        sam=lookup.get((method.replace("-Adam","-SAM"),condition,seed,direction,radius))
        if sam is None:continue
        pairs.append(dict(objective=method.split("-")[0],condition=condition,adaptation_seed=seed,
                          direction=direction,evaluation_radius=radius,
                          value_mae_sam_minus_adam=sam["perturbed_model_value_mae"]-adam["perturbed_model_value_mae"],
                          value_gap_increase_sam_minus_adam=sam["value_gap_increase"]-adam["value_gap_increase"],
                          loss_increase_sam_minus_adam=sam["prediction_loss_increase"]-adam["prediction_loss_increase"]))
    fb.write_csv(Path(output)/"paired_value_robustness.csv",pairs)
    return dict(completed_cells=done,target_cells=len(cells),bank_rows=len(rows),
                summary_rows=len(summary),paired_rows=len(pairs),theory_rows=len(theory))

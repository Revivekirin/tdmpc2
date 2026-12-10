"""Matched-policy terminal-Q and held-out Bellman diagnostics."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from . import final_b_evaluation as fb
from . import terminal_q_analysis as tq
from .checkpoint_control_runner import _state_digest, load_agent
from .tq_validation_reference import HORIZON, DISCOUNT, REPETITIONS, prior_action


def read_csv(path):
    with Path(path).open(newline="") as stream:return list(csv.DictReader(stream))


def statistics(values):
    values=list(values)
    if not values:raise ValueError("Empty metric sample")
    return dict(bias=mean(values),mae=mean(abs(x) for x in values),
                rmse=math.sqrt(mean(x*x for x in values)))


def q_value(model,cfg,z,action,heads,*,target=False,aggregation="min"):
    """Decode the same two heads as real TD-MPC2, with fixed common indices."""
    from common.math import two_hot_inv
    import torch
    net=model._target_Qs if target else model._Qs
    output=net(torch.cat((z,action),dim=-1))
    decoded=two_hot_inv(output[heads],cfg)
    if aggregation=="min":return decoded.min(0).values
    if aggregation=="avg":return decoded.sum(0)/2
    raise ValueError("Unsupported Q aggregation")


def heads_for_seed(device,num_q,seed):
    import torch
    generator=torch.Generator(device=device).manual_seed(seed)
    return torch.randperm(num_q,device=device,generator=generator)[:2]


def check_policy_prior_frozen(model,nominal_model):
    import torch
    nominal=nominal_model.state_dict()
    actual=model.state_dict()
    keys=[key for key in nominal if key.startswith(("_pi.","_encoder."))]
    if not keys or not all(torch.equal(actual[k],nominal[k]) for k in keys):
        raise AssertionError("Adapted policy prior or encoder differs from nominal")


def evaluate_cell(cell,condition_references,banks,nominal_checkpoint,nominal_agent,*,
                  reference_repetitions=REPETITIONS):
    """One checkpoint and three common terminal states; no simulator rollout."""
    import torch
    from common import math as math_core
    if len(condition_references)!=3 or len(banks)!=3:
        raise ValueError("Expected three held-out terminal states")
    agent=load_agent(Path(cell["checkpoint"]),Path(nominal_checkpoint))
    before=_state_digest(agent.model.state_dict())
    check_policy_prior_frozen(agent.model,nominal_agent.model)
    if cell["method"] in ("Frozen","D1-Adam","DH-Adam") and not tq.frozen_critic_check(agent.model,nominal_checkpoint):
        raise AssertionError("Frozen/D-only critic differs from pretrained parent")
    rows=[]
    with torch.no_grad():
        for reference,bank in zip(condition_references,banks):
            repeats=reference["repetitions"]
            if len(repeats)!=reference_repetitions:
                raise ValueError("Policy-prior MC repetition coverage differs")
            seed=int(reference["bank_seed"])
            if seed!=bank["seed"] or reference["source_bank_sha256"]!=bank["bank_sha256"]:
                raise ValueError("Reference trajectory and checkpoint bank differ")
            ref_values=[float(r["shifted"]["return_sample"]) for r in repeats]
            q_ref=mean(ref_values)
            ref_sd=stdev(ref_values)
            terminal=reference["terminal_observation"]
            action=reference["terminal_action"]
            device=agent.device
            obs=torch.as_tensor(bank["observations"][0:1],device=device,dtype=torch.float32)
            true_obs=torch.as_tensor(terminal,device=device,dtype=torch.float32).reshape(1,-1)
            z=agent.model.encode(obs,None)
            z_true=agent.model.encode(true_obs,None)
            for h in range(HORIZON):
                a=torch.as_tensor(bank["actions"][h:h+1],device=device,dtype=torch.float32)
                z=agent.model.next(z,a,None)
            a_h=torch.as_tensor(action,device=device,dtype=torch.float32).reshape(1,-1)
            heads=heads_for_seed(device,agent.cfg.num_q,seed)
            online_imag=q_value(agent.model,agent.cfg,z,a_h,heads,aggregation="min")
            online_true=q_value(agent.model,agent.cfg,z_true,a_h,heads,aggregation="min")
            planner_avg=q_value(agent.model,agent.cfg,z_true,a_h,heads,aggregation="avg")
            frozen_true=q_value(nominal_agent.model,nominal_agent.cfg,z_true,a_h,heads,aggregation="min")
            q_imag=float(online_imag.reshape(-1)[0]);q_obs=float(online_true.reshape(-1)[0])
            q_frozen=float(frozen_true.reshape(-1)[0])
            a_error=q_imag-q_obs;b_error=q_obs-q_ref;c_error=q_imag-q_ref
            if not math.isclose(c_error,a_error+b_error,abs_tol=1e-7):
                raise AssertionError("A+B=C identity failed")
            first=repeats[0]["shifted"]
            if any(abs(r["shifted"]["first_reward"]-first["first_reward"])>1e-5 or
                   r["shifted"]["first_terminated"]!=first["first_terminated"]
                   for r in repeats):
                raise ValueError("First reference transition differs across MC repeats")
            next_obs=torch.as_tensor(first["first_next_observation"],device=device,
                                     dtype=torch.float32).reshape(1,-1)
            z_next=agent.model.encode(next_obs,None)
            a_next=prior_action(nominal_agent.model,first["first_next_observation"],
                                seed*100+29)
            a_next=torch.as_tensor(a_next,device=device,dtype=torch.float32).reshape(1,-1)
            next_heads=heads_for_seed(device,agent.cfg.num_q,seed+991)
            mask=0. if first["first_terminated"] else 1.
            current_target=float(q_value(agent.model,agent.cfg,z_next,a_next,next_heads,
                                         target=True,aggregation="min").reshape(-1)[0])
            fixed_target=float(q_value(nominal_agent.model,nominal_agent.cfg,z_next,a_next,next_heads,
                                       target=True,aggregation="min").reshape(-1)[0])
            reward=float(first["first_reward"])
            td_current=reward+DISCOUNT*mask*current_target
            td_fixed=reward+DISCOUNT*mask*fixed_target
            logits=agent.model._Qs(torch.cat((z_true,a_h),dim=-1))
            categorical=float(torch.stack([math_core.soft_ce(head,
                torch.as_tensor([[td_current]],device=device),agent.cfg).mean() for head in logits]).mean())
            rows.append(dict(run_id=cell["run_id"],method=cell["method"],
                condition=fb.condition_label(cell["shift"]) if cell["shift"] else "nominal",
                adaptation_seed=cell["adaptation_seed"],bank_seed=seed,
                reference_policy="frozen_stochastic_policy_prior",
                reference_repetitions=len(repeats),reference_return_mean=q_ref,
                reference_return_sd=ref_sd,reference_return_se=ref_sd/math.sqrt(len(repeats)),
                reference_return_mean_absolute=mean(abs(v) for v in ref_values),
                q_imagined_min=q_imag,q_true_latent_min=q_obs,
                q_true_latent_planner_avg=float(planner_avg.reshape(-1)[0]),
                q_frozen_true_min=q_frozen,q_output_displacement=q_obs-q_frozen,
                a_dynamics_induced=a_error,b_intrinsic_critic=b_error,c_total_error=c_error,
                h3_latent_mse=float((z-z_true).square().mean()),
                current_target_q=current_target,fixed_frozen_target_q=fixed_target,
                td_target_current=td_current,td_target_fixed=td_fixed,
                bellman_residual_current=q_obs-td_current,
                bellman_residual_fixed_target=q_obs-td_fixed,
                categorical_critic_loss_current_target=categorical,
                categorical_loss_semantics="heldout_true_latent_one_position_not_full_multistep_objective",
                q_head_indices=heads.tolist(),target_q_head_indices=next_heads.tolist(),
                terminal_action=action,terminal_observation=terminal,
                first_reward=reward,first_terminated=bool(first["first_terminated"])))
    if _state_digest(agent.model.state_dict())!=before:
        raise AssertionError("Checkpoint changed during Q validation")
    return rows


def aggregate(output,cells,raw_path,nominal_rows,shifted_mpc_rows,controlled_rows):
    output=Path(output);all_rows=[]
    for cell in cells:
        path=raw_path(output,cell)
        if not path.is_file():continue
        value=json.loads(path.read_text())
        if value.get("run_id")!=cell["run_id"] or value.get("status")!="PASS":
            raise ValueError("Incompatible Q validation raw cell")
        all_rows.extend(value["rows"])
    fb.write_csv(output/"critic_recovery.csv",all_rows)
    fb.write_csv(output/"bellman_residual.csv",[
        {k:r[k] for k in ("run_id","method","condition","adaptation_seed","bank_seed",
            "reference_return_mean","q_true_latent_min","bellman_residual_current",
            "bellman_residual_fixed_target","td_target_current","td_target_fixed",
            "categorical_critic_loss_current_target","categorical_loss_semantics",
            "current_target_q","fixed_frozen_target_q")}
        for r in all_rows])
    grouped=defaultdict(list)
    for r in all_rows:
        grouped[(r["method"],r["condition"],r["adaptation_seed"])].append(r)
    summaries=[]
    for (method,condition,seed),group in grouped.items():
        row=dict(method=method,condition=condition,adaptation_seed=seed,
                 reference_seeds=len(group),reference_repetitions=sum(r["reference_repetitions"] for r in group),
                 reference_return_mean=mean(r["reference_return_mean"] for r in group),
                 q_output_displacement_mean=mean(r["q_output_displacement"] for r in group))
        for key,label in (("a_dynamics_induced","a"),("b_intrinsic_critic","true_latent"),
                          ("c_total_error","imagined_latent"),
                          ("bellman_residual_current","bellman_current"),
                          ("bellman_residual_fixed_target","bellman_fixed")):
            row.update({f"{label}_{k}":v for k,v in statistics(r[key] for r in group).items()})
        row["relative_true_latent_mae"]=row["true_latent_mae"]/max(
            mean(r["reference_return_mean_absolute"] for r in group),1e-12)
        summaries.append(row)
    fb.write_csv(output/"critic_recovery_summary.csv",summaries)
    lookup={(r["method"],r["condition"],r["adaptation_seed"]):r for r in summaries}
    pairs=[]
    frozen_pairs=[]
    for condition in sorted({c["condition"] for c in summaries if c["condition"]!="nominal"}):
        for seed in (42000001,42000002,42000003):
            for d,dq in (("D1-Adam","DQ1-Adam"),("DH-Adam","DQH-Adam")):
                base=lookup.get((d,condition,seed));adapt=lookup.get((dq,condition,seed))
                if base is None or adapt is None:continue
                pairs.append(dict(condition=condition,adaptation_seed=seed,d_method=d,dq_method=dq,
                    **{f"{key}_dq_minus_d":adapt[key]-base[key] for key in
                       ("true_latent_mae","true_latent_rmse","true_latent_bias",
                        "imagined_latent_mae","bellman_current_mae","q_output_displacement_mean")}))
            frozen=lookup.get(("Frozen",condition,0))
            for dq in ("DQ1-Adam","DQH-Adam"):
                adapted=lookup.get((dq,condition,seed))
                if frozen is None or adapted is None:continue
                frozen_pairs.append(dict(condition=condition,adaptation_seed=seed,
                    frozen_method="Frozen",adapted_method=dq,
                    **{f"{key}_adapted_minus_frozen":adapted[key]-frozen[key] for key in
                       ("true_latent_mae","true_latent_rmse","true_latent_bias",
                        "imagined_latent_mae","bellman_current_mae")}))
    fb.write_csv(output/"paired_critic_contrasts.csv",pairs)
    fb.write_csv(output/"frozen_vs_dq_contrasts.csv",frozen_pairs)
    fb.write_csv(output/"nominal_q_baseline.csv",nominal_rows)
    fb.write_csv(output/"controlled_dynamics_value_shift.csv",controlled_rows)
    return dict(completed_cells=sum(raw_path(output,c).is_file() for c in cells),
                target_cells=len(cells),critic_rows=len(all_rows),paired_rows=len(pairs),
                frozen_pair_rows=len(frozen_pairs),
                nominal_rows=len(nominal_rows),controlled_rows=len(controlled_rows))

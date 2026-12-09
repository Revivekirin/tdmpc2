"""Read-only terminal-Q decomposition on shared frozen-MPC simulator trajectories."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import final_b_evaluation as fb
from . import final_c_value as fc
from .checkpoint_control_runner import _state_digest, load_agent
from .checkpoint_load import resolved_model_state

METHODS=("D1-Adam","DH-Adam","DQ1-Adam","DQH-Adam")
HORIZON=3
DISCOUNT=.995
START=0  # maximizes observed continuation length before the bank's 1000-step truncation


def audit_planner_config(nominal_checkpoint):
    """Pin experimental constants to the saved pretrained configuration."""
    config=json.loads((Path(nominal_checkpoint)/"metadata.json").read_text())["config"]
    fraction=float(config["episode_length"])/float(config["discount_denom"])
    discount=min(max((fraction-1)/fraction,float(config["discount_min"])),
                 float(config["discount_max"]))
    if (int(config["horizon"])!=HORIZON or not math.isclose(discount,DISCOUNT,abs_tol=1e-12)
        or bool(config["episodic"]) or bool(config["multitask"]) or int(config["num_q"])<2):
        raise ValueError("Nominal planner configuration differs from terminal-Q protocol")
    return dict(planning_horizon=int(config["horizon"]),discount=discount,
                num_q=int(config["num_q"]),num_bins=int(config["num_bins"]),
                episodic=bool(config["episodic"]),multitask=bool(config["multitask"]),
                entropy_coef=float(config["entropy_coef"]),
                num_pi_trajs=int(config["num_pi_trajs"]),
                episode_length=int(config["episode_length"]))


def semantics_text(config):
    return ("# TD-MPC2 terminal-Q reference semantics\n\n"
        f"- Saved planner horizon: {config['planning_horizon']}; discount: {config['discount']}; "
        f"Q ensemble heads: {config['num_q']}; two-hot bins: {config['num_bins']}.\n"
        "- Planner terminal action: stochastic policy-prior sample from the imagined terminal latent. "
        "This experiment fixes the recorded Frozen-MPC action at the true terminal observation for every checkpoint; "
        "it does not reproduce checkpoint-specific terminal policy actions.\n"
        "- Planner terminal Q: online Q ensemble, two randomly selected heads, two_hot_inv decoding, "
        "arithmetic mean. This experiment fixes the same selected two heads for true and imagined latents "
        "within each reference window.\n"
        "- Reward: model reward head decoded by two_hot_inv; three rewards at steps 0,1,2, "
        "then discount^3 times online terminal Q.\n"
        "- Critic TD target: sampled policy-prior action at real encoded successor, min of two randomly "
        "selected target-Q heads, with a terminated mask. The environment exposes terminated and truncated "
        "separately; the TD target masks termination, while the 1000-step time limit is truncation. "
        "This differs from planner scoring.\n"
        f"- Entropy coefficient {config['entropy_coef']} appears in policy-prior training loss, "
        "not as a separate reward or terminal-Q term in planner _estimate_value.\n"
        f"- This checkpoint has episodic={config['episodic']}; no model termination head is used in planner scoring. "
        "The simulator bank ends at its 1000-step truncation; the reference is a finite observed return "
        "and no post-truncation tail is imputed.\n"
        "- Reference bank source: actual fixed-shift simulator trajectories collected by Frozen closed-loop MPC. "
        "The true terminal observation and following action/rewards are recorded in the same bank trajectory. "
        "No simulator-state inversion or new rollout is required.\n"
        "- D-only critic tensors are checked against the nominal parent. The current DQ adaptation code "
        "updates dynamics and Q in separate optimizer steps and asserts that Q-loss gradients do not reach "
        "dynamics parameters; this probe makes no Q-to-dynamics gradient-flow claim.\n")


def select_cells(p3_root,reuse_root,nominal_checkpoint,shifted_bank):
    all_cells,banks,queue,nominal_sha=fb.select_cells(p3_root,reuse_root,nominal_checkpoint,shifted_bank)
    selected=[c for c in all_cells if c["experiment"]=="frozen" or
              (c["experiment"]=="e2-shifted" and c["method"] in METHODS)]
    if len(selected)!=130 or len({c["shift"] for c in selected})!=10:
        raise ValueError("Terminal-Q requires 10 Frozen + 120 Adam final cells")
    return selected,banks,queue,nominal_sha


def make_reference(bank_rows,bank_data,*,discount=DISCOUNT,horizon=HORIZON,start=START):
    """Observed simulator tail after a_H; continuation is the bank's frozen MPC."""
    if len(bank_rows)!=len(bank_data):raise ValueError("Bank identity count differs")
    result=[]
    for record,bank in zip(bank_rows,bank_data):
        if ("rewards" not in bank or len(bank["observations"])!=len(bank["actions"])+1 or
            len(bank["rewards"])!=len(bank["actions"]) or len(bank["actions"])<=start+horizon):
            raise ValueError("Reference has no matched terminal action or reward tail")
        actions=bank["actions"]
        rewards=bank["rewards"]
        h3=sum(discount**i*float(rewards[start+i]) for i in range(horizon))
        tail=sum(discount**i*float(rewards[start+horizon+i])
                 for i in range(len(rewards)-start-horizon))
        if not math.isfinite(h3+tail):raise ValueError("Nonfinite reference return")
        result.append(dict(bank_seed=record["seed"],bank_sha256=record["sha256"],
                           start_step=start,terminal_step=start+horizon,
                           action_h=[float(x) for x in actions[start+horizon]],
                           terminal_observation=[float(x) for x in bank["observations"][start+horizon]],
                           actual_h3_reward_sum=h3,q_reference=tail,
                           continuation_steps=len(rewards)-start-horizon,
                           truncated_at_bank_end=True,
                           reference_policy="frozen_closed_loop_MPC",
                           terminal_action_source="recorded_frozen_MPC_action_at_H"))
    if len({r["bank_sha256"] for r in result})!=len(result):
        raise ValueError("Reference bank repeated a trajectory")
    return result


def q_pair(model,cfg,predicted,true_latent,terminal_action,*,seed):
    """Planner's online Q: decode two common heads and average them."""
    import torch
    from common.math import two_hot_inv
    if cfg.num_q<2:raise ValueError("Planner requires two Q heads")
    generator=torch.Generator(device=predicted.device).manual_seed(int(seed))
    heads=torch.randperm(cfg.num_q,device=predicted.device,generator=generator)[:2]
    def evaluate(z):
        outputs=model._Qs(torch.cat((z,terminal_action),dim=-1))
        return two_hot_inv(outputs[heads],cfg).sum(0)/2
    return float(evaluate(predicted).reshape(-1)[0]),float(evaluate(true_latent).reshape(-1)[0]),heads.tolist()


def signed_decomposition(q_imagined,q_true_latent,q_reference,predicted_reward,actual_reward,*,
                         discount=DISCOUNT,horizon=HORIZON):
    a=q_imagined-q_true_latent
    b=q_true_latent-q_reference
    c=q_imagined-q_reference
    cross=2*a*b
    oracle_delta=b*b-c*c
    reward_error=predicted_reward-actual_reward
    terminal_error=discount**horizon*c
    model_score=predicted_reward+discount**horizon*q_imagined
    reference_score=actual_reward+discount**horizon*q_reference
    score_error=model_score-reference_score
    if not math.isclose(c,a+b,rel_tol=1e-10,abs_tol=1e-8):
        raise AssertionError("Terminal-Q additive identity failed")
    if not math.isclose(c*c,a*a+b*b+cross,rel_tol=1e-10,abs_tol=1e-7):
        raise AssertionError("Terminal-Q square identity failed")
    if not math.isclose(score_error,reward_error+terminal_error,rel_tol=1e-10,abs_tol=1e-7):
        raise AssertionError("Planning-score decomposition failed")
    return dict(a_dynamics_induced=a,b_intrinsic_critic=b,c_total_terminal_q=c,
                a_squared=a*a,b_squared=b*b,interaction_2ab=cross,
                cancellation=a*b<0,amplification=a*b>0,
                oracle_latent_delta_squared_error=oracle_delta,
                oracle_latent_worsens_squared_error=oracle_delta>0,
                theoretical_worsening_condition=2*a*b < -a*a,
                predicted_h3_reward_sum=predicted_reward,actual_h3_reward_sum=actual_reward,
                signed_reward_error=reward_error,discounted_terminal_q_error=terminal_error,
                planning_score_model=model_score,planning_score_reference=reference_score,
                signed_planning_score_error=score_error,
                planning_score_semantics="fixed_recorded_terminal_action",
                planning_error_cancellation=reward_error*terminal_error<0)


def frozen_critic_check(model,nominal_checkpoint):
    import torch
    nominal=resolved_model_state(torch.load(Path(nominal_checkpoint)/"model.pt",
                                            map_location="cpu",weights_only=True))
    actual=model.state_dict()
    keys=[k for k in nominal if k.startswith(("_Qs.","_target_Qs_params.","_detach_Qs_params."))]
    if not keys:raise ValueError("No critic tensors in nominal reference")
    return all(torch.equal(actual[k].detach().cpu(),nominal[k]) for k in keys)


def evaluate_cell(cell,bank_rows,bank_data,references,nominal_checkpoint,*,
                  discount=DISCOUNT,horizon=HORIZON):
    import torch
    if len(bank_rows)!=len(bank_data) or len(references)!=len(bank_rows):
        raise ValueError("Reference coverage differs")
    agent=load_agent(Path(cell["checkpoint"]),Path(nominal_checkpoint))
    digest_before=_state_digest(agent.model.state_dict())
    if cell["method"] in ("D1-Adam","DH-Adam","Frozen") and not frozen_critic_check(agent.model,nominal_checkpoint):
        raise AssertionError("D-only/Frozen critic changed from nominal parent")
    model=agent.model;device=agent.device
    # Reuse Final-C's H3 model reward-sum calculation, selecting its first
    # held-out window in every shared trajectory for the longest MC tail.
    reward_windows=fc.fixed_action_values(model,agent.cfg,bank_data,
                                          discount=discount,horizon=horizon)
    output=[]
    with torch.no_grad():
        for record,bank,ref,reward_window in zip(bank_rows,bank_data,references,reward_windows):
            if record["sha256"]!=ref["bank_sha256"] or record["seed"]!=ref["bank_seed"]:
                raise ValueError("Reference bank does not match checkpoint evaluation bank")
            start=ref["start_step"]
            starts,predictions,actual=reward_window
            if starts[0]!=start or not math.isclose(float(actual[0]),ref["actual_h3_reward_sum"],
                                                    rel_tol=1e-9,abs_tol=1e-7):
                raise ValueError("Final-C reward-sum reference differs")
            predicted_reward=float(predictions[0])
            obs=torch.as_tensor(bank["observations"][start:start+1],device=device,dtype=torch.float32)
            true_obs=torch.as_tensor(bank["observations"][start+horizon:start+horizon+1],device=device,dtype=torch.float32)
            z=model.encode(obs,None)
            z_true=model.encode(true_obs,None)
            for h in range(horizon):
                action=torch.as_tensor(bank["actions"][start+h:start+h+1],device=device,dtype=torch.float32)
                z=model.next(z,action,None)
            matched_h3_mse=float((z-z_true).square().mean())
            a_h=torch.as_tensor(ref["action_h"],device=device,dtype=torch.float32).reshape(1,-1)
            q_imagined,q_true,heads=q_pair(model,agent.cfg,z,z_true,a_h,seed=record["seed"])
            metric=signed_decomposition(q_imagined,q_true,ref["q_reference"],
                                        predicted_reward,ref["actual_h3_reward_sum"],
                                        discount=discount,horizon=horizon)
            output.append(dict(bank_seed=record["seed"],bank_sha256=record["sha256"],
                               start_step=start,terminal_step=start+horizon,
                               continuation_steps=ref["continuation_steps"],
                               matched_h3_latent_mse=matched_h3_mse,
                               q_head_indices=heads,q_imagined=q_imagined,
                               q_true_latent=q_true,q_reference=ref["q_reference"],**metric))
    if _state_digest(model.state_dict())!=digest_before:
        raise AssertionError("Terminal-Q evaluation changed checkpoint parameters")
    return dict(rows=output,critic_frozen_verified=(cell["method"] in ("D1-Adam","DH-Adam","Frozen")),
                restoration_status="PASS")


def read_csv(path):
    with Path(path).open(newline="") as stream:return list(csv.DictReader(stream))


def _stats(values):
    return dict(mae=mean(abs(v) for v in values),rmse=math.sqrt(mean(v*v for v in values)),
                bias=mean(values))


def aggregate(output,cells,raw_path,control_csv,final_b_output):
    output=Path(output);rows=[];complete=0
    for cell in cells:
        source=raw_path(output,cell)
        if not source.is_file():continue
        result=json.loads(source.read_text())
        if result.get("run_id")!=cell["run_id"] or result.get("restoration_status")!="PASS":
            raise ValueError("Invalid terminal-Q raw cell")
        complete+=1
        for item in result["rows"]:
            rows.append(dict(run_id=cell["run_id"],experiment=cell["experiment"],
                             method=cell["method"],condition=fb.condition_label(cell["shift"]),
                             adaptation_seed=cell["adaptation_seed"],**item))
    fb.write_csv(output/"signed_error_decomposition.csv",rows)
    fb.write_csv(output/"terminal_q_metrics.csv",[
        {k:r[k] for k in ("run_id","experiment","method","condition","adaptation_seed","bank_seed",
                           "matched_h3_latent_mse","q_imagined","q_true_latent","q_reference","a_dynamics_induced",
                           "b_intrinsic_critic","c_total_terminal_q","q_head_indices")}
        for r in rows])
    fb.write_csv(output/"oracle_latent_diagnostics.csv",[
        {k:r[k] for k in ("run_id","method","condition","adaptation_seed","bank_seed",
                           "a_squared","b_squared","interaction_2ab","oracle_latent_delta_squared_error",
                           "oracle_latent_worsens_squared_error","theoretical_worsening_condition")}
        for r in rows])
    fb.write_csv(output/"planning_score_metrics.csv",[
        {k:r[k] for k in ("run_id","method","condition","adaptation_seed","bank_seed",
                           "predicted_h3_reward_sum","actual_h3_reward_sum","signed_reward_error",
                           "discounted_terminal_q_error","planning_score_model","planning_score_reference",
                           "signed_planning_score_error","planning_score_semantics",
                           "planning_error_cancellation")}
        for r in rows])
    by_run=defaultdict(list)
    for r in rows:by_run[(r["run_id"],r["method"],r["condition"],r["adaptation_seed"])].append(r)
    control=read_csv(control_csv)
    prediction=read_csv(Path(final_b_output)/"prediction_final.csv")
    by_prediction=defaultdict(list)
    for r in prediction:
        if int(r["horizon"])==3:
            by_prediction[r["run_id"]].append(r)
    selected_ids={c["run_id"] for c in cells}
    if any(len(by_prediction[run_id])!=20 for run_id in selected_ids):
        raise ValueError("Final-B H3 prediction coverage differs from 20 common banks per cell")
    h3={run_id:sum(float(r["mean_latent_mse"])*int(r["window_count"]) for r in items)/
               sum(int(r["window_count"]) for r in items)
        for run_id,items in by_prediction.items() if run_id in selected_ids}
    frozen_h3={fb.condition_label(c["shift"]):h3[c["run_id"]]
               for c in cells if c["experiment"]=="frozen"}
    control_groups=defaultdict(list)
    for r in control:
        if r["experiment"] not in ("frozen","e2-shifted") or int(r["environment_steps"]) not in (0,10000):continue
        env=json.loads(r["evaluation_environment"])
        if env.get("mode")!="fixed":continue
        key=(r["method"],fb.condition_label((env["parameter"],float(env["severity"]))),r["adaptation_seed"])
        if r["shift_parameter"]==env["parameter"] and float(r["shift_value"])==float(env["severity"]):
            control_groups[key].append(float(r["episode_return"]))
    integrated=[]
    for (run_id,method,condition,seed),group in by_run.items():
        actual_return=control_groups.get((method,condition,str(seed)))
        if not actual_return:raise ValueError(f"Missing matched P4-A shifted return: {method} {condition} {seed}")
        row=dict(run_id=run_id,method=method,condition=condition,adaptation_seed=seed,
                 bank_count=len(group),heldout_return_mean=mean(actual_return),
                 h3_latent_mse=h3[run_id],
                 h3_frozen_relative_improvement=frozen_h3[condition]-h3[run_id],
                 matched_reference_h3_latent_mse=mean(float(r["matched_h3_latent_mse"]) for r in group),
                 control_evaluation_seeds=len(actual_return),
                 cancellation_frequency=mean(float(r["cancellation"]) for r in group),
                 amplification_frequency=mean(float(r["amplification"]) for r in group),
                 oracle_worsens_frequency=mean(float(r["oracle_latent_worsens_squared_error"]) for r in group))
        for field,label in (("a_dynamics_induced","a"),("b_intrinsic_critic","b"),
                            ("c_total_terminal_q","c"),("signed_planning_score_error","planning")):
            row.update({f"{label}_{name}":value for name,value in _stats([float(r[field]) for r in group]).items()})
        integrated.append(row)
    fb.write_csv(output/"integrated_prediction_q_control.csv",integrated)
    lookup={(r["method"],r["condition"],r["adaptation_seed"]):r for r in integrated}
    paired=[]
    for method in ("D1-Adam","DH-Adam"):
        counterpart=method.replace("D1-","DQ1-").replace("DH-","DQH-")
        for (m,condition,seed),d in lookup.items():
            if m!=method:continue
            q=lookup.get((counterpart,condition,seed))
            if q is None:
                if complete==len(cells):
                    raise ValueError("Missing matched DQ checkpoint in completed evaluation")
                continue
            paired.append(dict(condition=condition,adaptation_seed=seed,d_method=method,dq_method=counterpart,
                               **{f"{metric}_dq_minus_d":q[metric]-d[metric] for metric in
                                  ("a_mae","b_mae","c_mae","planning_mae","heldout_return_mean")}))
            paired[-1]["h3_latent_mse_dq_minus_d"]=q["h3_latent_mse"]-d["h3_latent_mse"]
    fb.write_csv(output/"paired_d_vs_dq_contrasts.csv",paired)
    return dict(completed_cells=complete,target_cells=len(cells),signed_rows=len(rows),
                integrated_rows=len(integrated),paired_rows=len(paired))

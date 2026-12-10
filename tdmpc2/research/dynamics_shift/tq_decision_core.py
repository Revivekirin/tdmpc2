"""Common-candidate scores and within-checkpoint critic intervention diagnostics."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from . import final_b_evaluation as fb
from . import tq_validation_reference as reference

DISCOUNT=reference.DISCOUNT
HORIZON=reference.HORIZON
CANDIDATES=8
REPETITIONS=4
EVAL_SEEDS=reference.EVAL_SEEDS
METHODS=("Frozen","D1-Adam","DH-Adam","DQ1-Adam","DQH-Adam")


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).digest()[:8],"big")%(2**31)


def candidate_actions(nominal_agent,observation,bank_actions,condition,seed,*,count=CANDIDATES):
    """One recorded MPPI prefix, one frozen-prior trajectory, Gaussian first-iteration draws."""
    import torch
    if count<3:raise ValueError("Need bank, policy and Gaussian candidates")
    bank=np.asarray(bank_actions[:HORIZON],dtype=np.float32)
    if len(bank)!=HORIZON:raise ValueError("Bank has no H3 prefix")
    actions=[bank]
    model=nominal_agent.model;device=nominal_agent.device
    z=model.encode(torch.as_tensor(observation,device=device,dtype=torch.float32).reshape(1,-1),None)
    pi=[]
    with torch.no_grad():
        for step in range(HORIZON):
            action=reference.prior_action(model,observation,
                                          stable_seed(condition,seed,"prior",step)) if step==0 else None
            if step:
                devices=[z.device.index if z.device.index is not None else torch.cuda.current_device()] if z.device.type=="cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(stable_seed(condition,seed,"prior",step))
                    action=model.pi(z,None)[0][0].detach().cpu().numpy()
            action=np.asarray(action,dtype=np.float32).clip(-1,1)
            pi.append(action)
            z=model.next(z,torch.as_tensor(action,device=device).reshape(1,-1),None)
    actions.append(np.stack(pi))
    rng=np.random.default_rng(stable_seed(condition,seed,"gaussian"))
    std=float(nominal_agent.cfg.max_std)
    for _ in range(count-2):
        actions.append(np.clip(rng.normal(0,std,size=bank.shape),-1,1).astype(np.float32))
    return actions


def integration_state_hash(env):
    """Hash the complete MuJoCo integration state, not just the observation."""
    import mujoco
    raw=env.unwrapped
    signature=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(raw.model,signature),dtype=np.float64)
    mujoco.mj_getState(raw.model,raw.data,state,signature)
    return reference.digest_array(state)


def simulator_rng_hash(env):
    state=env.unwrapped.np_random.bit_generator.state
    return hashlib.sha256(repr(state).encode()).hexdigest()


def reference_candidate(shift,condition,seed,candidate_id,actions,model,initial_observation,
                        *,part_a=None,repetitions=REPETITIONS,expected_reset_state_sha256=None,
                        expected_rng_sha256=None):
    """Real H3 transition and candidate-specific matched-prior continuation."""
    actions=np.asarray(actions,dtype=np.float32)
    if actions.shape[0]!=HORIZON:raise ValueError("Candidate horizon differs")
    if part_a is not None:
        if candidate_id!=0 or not np.allclose(part_a["terminal_action"],
                                                part_a["repetitions"][0]["terminal_action"]):
            raise ValueError("Part A reference is not the recorded prefix candidate")
    records=[];terminal=None;h3_reward=None;first_action=None;reset_hash=None;rng_hash=None
    for rep in range(repetitions):
        env=reference.environment(shift,seed)
        try:
            obs,_=env.reset(seed=seed)
            if not np.allclose(obs,initial_observation,rtol=1e-6,atol=1e-5):
                raise ValueError("Candidate reset state is not common")
            observed_hash=integration_state_hash(env)
            if (reset_hash is not None and observed_hash!=reset_hash) or (expected_reset_state_sha256 is not None and
                 observed_hash!=expected_reset_state_sha256):
                raise ValueError("Candidate MuJoCo reset integration state differs")
            reset_hash=observed_hash
            observed_rng=simulator_rng_hash(env)
            if (rng_hash is not None and observed_rng!=rng_hash) or (expected_rng_sha256 is not None and
                observed_rng!=expected_rng_sha256):
                raise ValueError("Candidate simulator RNG state differs")
            rng_hash=observed_rng
            rewards=[]
            for step,action in enumerate(actions):
                obs,reward,terminated,truncated,_=env.step(action)
                if terminated or truncated:raise ValueError("Candidate ended inside planning horizon")
                rewards.append(float(reward))
            actual_h3=sum(DISCOUNT**i*r for i,r in enumerate(rewards))
            if terminal is None:
                terminal=np.asarray(obs).copy();h3_reward=actual_h3
                if part_a is not None:
                    if not np.allclose(terminal,part_a["terminal_observation"],rtol=1e-5,atol=2e-4):
                        raise ValueError("Part A terminal state differs")
                    first_action=np.asarray(part_a["terminal_action"],dtype=np.float32)
                else:
                    first_action=reference.prior_action(model,terminal,
                        stable_seed(condition,seed,candidate_id,"terminal"))
            elif not np.allclose(terminal,obs,rtol=1e-7,atol=1e-7) or not math.isclose(h3_reward,actual_h3,abs_tol=1e-6):
                raise ValueError("Candidate prefix differs across repetitions")
            if part_a is not None:
                prior=part_a["repetitions"][rep]["shifted"]
                # The bank-prefix candidate is replayed only to verify the common state.
                records.append(float(prior["return_sample"]))
            else:
                continued=reference.continuation(env,model,terminal,first_action,seed=seed,rep=rep)
                records.append(float(continued["return_sample"]))
        finally:env.close()
    return dict(condition=condition,bank_seed=seed,candidate_id=candidate_id,
                reset_state_sha256=reset_hash,reset_rng_sha256=rng_hash,
                candidate_source="recorded_frozen_MPC_prefix" if candidate_id==0 else
                                 "frozen_policy_prior" if candidate_id==1 else "planner_gaussian_first_iteration",
                actions=actions.tolist(),initial_observation=np.asarray(initial_observation).tolist(),
                terminal_observation=terminal.tolist(),terminal_action=np.asarray(first_action).tolist(),
                actual_h3_reward_sum=h3_reward,reference_return_samples=records,
                reference_return_mean=mean(records),reference_return_sd=stdev(records),
                reference_score_mean=h3_reward+DISCOUNT**HORIZON*mean(records),
                reference_score_se=DISCOUNT**HORIZON*stdev(records)/math.sqrt(len(records)),
                continuation_policy="frozen_stochastic_policy_prior",
                reference_semantics="finite_candidate_fixed_terminal_action_not_actual_MPPI",
                part_a_reused=part_a is not None)


def critic_state(model):
    return {k:v.detach().clone() for k,v in model._Qs.state_dict().items()}


def replace_planner_critic(agent,nominal_agent):
    """Only online Q tensors used by MPC may change; return exact restoration handle."""
    import torch
    model=agent.model
    original=critic_state(model)
    before=model.state_dict()
    non_q={k:v.detach().clone() for k,v in before.items()
           if not k.startswith(("_Qs.","_detach_Qs_params."))}
    model._Qs.load_state_dict(nominal_agent.model._Qs.state_dict(),strict=True)
    if not all(torch.equal(model.state_dict()[k],v) for k,v in non_q.items()):
        raise AssertionError("Critic intervention changed a non-online-Q tensor")
    if not all(torch.equal(model._Qs.state_dict()[k],v)
               for k,v in nominal_agent.model._Qs.state_dict().items()):
        raise AssertionError("Nominal planner critic did not transfer exactly")
    return original,non_q


def restore_planner_critic(agent,original,non_q):
    import torch
    agent.model._Qs.load_state_dict(original,strict=True)
    if not all(torch.equal(agent.model._Qs.state_dict()[k],v) for k,v in original.items()):
        raise AssertionError("Adapted planner critic was not restored")
    if not all(torch.equal(agent.model.state_dict()[k],v) for k,v in non_q.items()):
        raise AssertionError("Non-online-Q tensor changed during intervention")


def model_scores(agent,references,*,method,condition,adaptation_seed,variant="original"):
    """Score common sequences with H3 decoded reward and fixed terminal action."""
    import torch
    from common.math import two_hot_inv
    from .tq_validation_metrics import q_value,heads_for_seed
    rows=[];model=agent.model;device=agent.device
    with torch.no_grad():
        for item in references:
            seed=item["bank_seed"];candidate=item["candidate_id"]
            z=model.encode(torch.as_tensor(item["initial_observation"],dtype=torch.float32,
                                           device=device).reshape(1,-1),None)
            reward_sum=0.
            for step,action in enumerate(item["actions"]):
                a=torch.as_tensor(action,dtype=torch.float32,device=device).reshape(1,-1)
                reward=float(two_hot_inv(model.reward(z,a,None),agent.cfg).reshape(-1)[0])
                reward_sum+=DISCOUNT**step*reward
                z=model.next(z,a,None)
            true_z=model.encode(torch.as_tensor(item["terminal_observation"],dtype=torch.float32,
                                               device=device).reshape(1,-1),None)
            terminal_action=torch.as_tensor(item["terminal_action"],dtype=torch.float32,
                                            device=device).reshape(1,-1)
            # The real planner samples one Q-head pair for the full candidate batch.
            heads=heads_for_seed(device,agent.cfg.num_q,stable_seed(condition,seed,"q_heads"))
            imagined_q=float(q_value(model,agent.cfg,z,terminal_action,heads,aggregation="avg"))
            observed_q=float(q_value(model,agent.cfg,true_z,terminal_action,heads,aggregation="avg"))
            score=reward_sum+DISCOUNT**HORIZON*imagined_q
            reference_score=item["reference_score_mean"]
            rows.append(dict(condition=condition,bank_seed=seed,candidate_id=candidate,
                candidate_source=item["candidate_source"],method=method,adaptation_seed=adaptation_seed,
                variant=variant,checkpoint_sha256="",reference_policy=item["continuation_policy"],
                model_h3_reward_sum=reward_sum,actual_h3_reward_sum=item["actual_h3_reward_sum"],
                imagined_terminal_q=imagined_q,true_latent_terminal_q=observed_q,
                reference_terminal_q=item["reference_return_mean"],
                reference_terminal_q_sd=item["reference_return_sd"],
                predicted_score=score,reference_score=reference_score,
                reference_score_se=item["reference_score_se"],
                absolute_score_error=score-reference_score,
                true_latent_q_error=observed_q-item["reference_return_mean"],
                q_heads=json.dumps(heads.tolist()),
                terminal_action=json.dumps(item["terminal_action"])))
    return rows


def _ranks(values):
    order=sorted(range(len(values)),key=lambda i:values[i])
    ranks=[0.]*len(values)
    start=0
    while start<len(order):
        stop=start+1
        while stop<len(order) and values[order[stop]]==values[order[start]]:stop+=1
        for index in order[start:stop]:ranks[index]=(start+stop-1)/2
        start=stop
    return ranks


def _pearson(x,y):
    mx,my=mean(x),mean(y)
    denom=(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))**.5
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/denom if denom else float("nan")


def _softmax(values,temperature):
    offset=max(values);weights=[math.exp(temperature*(v-offset)) for v in values]
    total=sum(weights)
    return [v/total for v in weights]


def candidate_metrics(rows,*,temperature=.5,top_k=2):
    """Candidate-level errors; finite-set argmax and MPPI-like weights are labeled separately."""
    rows=sorted(rows,key=lambda r:r["candidate_id"])
    if len(rows)!=CANDIDATES or [r["candidate_id"] for r in rows]!=list(range(CANDIDATES)):
        raise ValueError("Candidate coverage differs")
    predicted=[float(r["predicted_score"]) for r in rows]
    actual=[float(r["reference_score"]) for r in rows]
    errors=[a-b for a,b in zip(predicted,actual)]
    centered=[e-mean(errors) for e in errors]
    n=len(rows);pair_diff=[errors[i]-errors[j] for i in range(n) for j in range(i+1,n)]
    concordant=discordant=tied_pred=tied_ref=0
    for i in range(n):
        for j in range(i+1,n):
            dx=predicted[i]-predicted[j];dy=actual[i]-actual[j]
            if dx==0 and dy==0:continue
            if dx==0:tied_pred+=1
            elif dy==0:tied_ref+=1
            elif dx*dy>0:concordant+=1
            else:discordant+=1
    denominator=math.sqrt((concordant+discordant+tied_pred)*
                          (concordant+discordant+tied_ref))
    kendall=(concordant-discordant)/denominator if denominator else float("nan")
    pbest=max(range(n),key=lambda i:predicted[i]);rbest=max(range(n),key=lambda i:actual[i])
    ptop=set(sorted(range(n),key=lambda i:predicted[i],reverse=True)[:top_k])
    rtop=set(sorted(range(n),key=lambda i:actual[i],reverse=True)[:top_k])
    pw=_softmax(predicted,temperature);rw=_softmax(actual,temperature)
    return dict(condition=rows[0]["condition"],bank_seed=rows[0]["bank_seed"],
        method=rows[0]["method"],adaptation_seed=rows[0]["adaptation_seed"],
        variant=rows[0]["variant"],candidate_count=n,reference_repetitions=REPETITIONS,
        absolute_score_mae=mean(abs(e) for e in errors),
        centered_score_mae=mean(abs(e) for e in centered),
        pairwise_score_difference_mae=mean(abs(v) for v in pair_diff),
        spearman=_pearson(_ranks(predicted),_ranks(actual)),kendall_tau=kendall,
        top_k=top_k,top_k_overlap=len(ptop&rtop)/top_k,
        predicted_best_candidate=pbest,reference_best_candidate=rbest,
        finite_candidate_regret=actual[rbest]-actual[pbest],
        candidate_margin=actual[rbest]-sorted(actual,reverse=True)[1],
        weight_total_variation=.5*sum(abs(a-b) for a,b in zip(pw,rw)),
        mppi_like_temperature=temperature,
        true_latent_q_mae=mean(abs(float(r["true_latent_q_error"])) for r in rows),
        imagined_q_mae=mean(abs(float(r["imagined_terminal_q"])-float(r["reference_terminal_q"])) for r in rows))


def aggregate_candidates(raw_files,output,*,temperature=.5):
    all_rows=[]
    for file in raw_files:
        if not Path(file).is_file():continue
        all_rows.extend(json.loads(Path(file).read_text())["rows"])
    fb.write_csv(Path(output)/"candidate_scores.csv",all_rows)
    groups=defaultdict(list)
    for row in all_rows:groups[(row["condition"],row["bank_seed"],row["method"],
                                row["adaptation_seed"],row["variant"])].append(row)
    metrics=[candidate_metrics(rows,temperature=temperature) for rows in groups.values()]
    fb.write_csv(Path(output)/"relative_error_metrics.csv",metrics)
    rank_fields=("condition","bank_seed","method","adaptation_seed","variant","candidate_count",
                 "spearman","kendall_tau","top_k","top_k_overlap","predicted_best_candidate",
                 "reference_best_candidate","finite_candidate_regret","candidate_margin",
                 "weight_total_variation","mppi_like_temperature")
    fb.write_csv(Path(output)/"candidate_ranking.csv",[
        {key:row[key] for key in rank_fields} for row in metrics])
    lookup={(r["condition"],r["bank_seed"],r["method"],r["adaptation_seed"],r["variant"]):r
            for r in metrics}
    pairs=[]
    for item in metrics:
        if item["variant"]!="adapted_critic":continue
        key=(item["condition"],item["bank_seed"],item["method"],item["adaptation_seed"],"nominal_critic")
        base=lookup.get(key)
        if base is None:raise ValueError("Missing within-checkpoint nominal critic candidate score")
        pairs.append(dict(condition=item["condition"],bank_seed=item["bank_seed"],
            method=item["method"],adaptation_seed=item["adaptation_seed"],
            delta_b_q=item["true_latent_q_mae"]-base["true_latent_q_mae"],
            delta_centered_mae=item["centered_score_mae"]-base["centered_score_mae"],
            delta_spearman=item["spearman"]-base["spearman"],
            delta_regret_q=item["finite_candidate_regret"]-base["finite_candidate_regret"],
            delta_weight_tv=item["weight_total_variation"]-base["weight_total_variation"]))
    return all_rows,metrics,pairs

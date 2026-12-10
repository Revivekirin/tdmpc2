"""Shared nominal/shifted policy-prior Monte-Carlo references for terminal Q."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from .terminal_q_analysis import DISCOUNT, HORIZON

EVAL_SEEDS=(43000001,43000002,43000003)
REPETITIONS=4
EPISODE_HORIZON=1000


def digest_array(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8).tobytes()).hexdigest()


def environment(shift,seed):
    from envs.nsgym.halfcheetah import HalfCheetah
    from envs.nsgym.severity import SeverityHalfCheetah
    if shift is None:
        return HalfCheetah(mode="nominal",seed=seed,max_episode_steps=EPISODE_HORIZON)
    return SeverityHalfCheetah(parameter=shift[0],severity=shift[1],schedule="fixed",
                              seed=seed,max_episode_steps=EPISODE_HORIZON)


def prior_action(model,observation,seed):
    """Frozen stochastic policy prior; seed is common across dynamics branches."""
    import torch
    device=next(model.parameters()).device
    devices=([device.index if device.index is not None else torch.cuda.current_device()]
             if device.type=="cuda" else [])
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        with torch.no_grad():
            encoded=model.encode(torch.as_tensor(observation,dtype=torch.float32,
                                                  device=device).reshape(1,-1),None)
            action,_=model.pi(encoded,None)
    return action[0].detach().cpu().numpy().astype(np.float64).clip(-1,1)


def replay_prefix(env,bank,seed):
    observation,_=env.reset(seed=seed)
    if not np.allclose(observation,bank["observations"][0],rtol=1e-6,atol=1e-5):
        raise ValueError("Bank reset observation does not match replay")
    for step in range(HORIZON):
        observation,reward,terminated,truncated,_=env.step(bank["actions"][step])
        if terminated or truncated:
            raise ValueError("Reference trajectory ended before terminal state")
        if not np.allclose(observation,bank["observations"][step+1],rtol=1e-5,atol=2e-4):
            raise ValueError(f"Bank observation differs after replay step {step+1}")
        if abs(float(reward)-float(bank["rewards"][step]))>2e-4:
            raise ValueError(f"Bank reward differs after replay step {step+1}")
    return observation


def same_terminal_state(source,target):
    """Copy full MuJoCo integration state, keeping each model's physical parameters."""
    import mujoco
    source_model,source_data=source.unwrapped.model,source.unwrapped.data
    target_model,target_data=target.unwrapped.model,target.unwrapped.data
    dimensions=("nq","nv","na","nu","nbody","njnt","ngeom")
    if any(getattr(source_model,k)!=getattr(target_model,k) for k in dimensions):
        raise ValueError("MuJoCo model topology differs")
    if source._step!=target._step or source.env.t!=target.env.t:
        raise ValueError("NS-Gym scheduler clocks differ at terminal state")
    signature=mujoco.mjtState.mjSTATE_INTEGRATION
    size=mujoco.mj_stateSize(source_model,signature)
    if size!=mujoco.mj_stateSize(target_model,signature):
        raise ValueError("MuJoCo integration state sizes differ")
    state=np.empty(size,dtype=np.float64)
    mujoco.mj_getState(source_model,source_data,state,signature)
    mujoco.mj_setState(target_model,target_data,state,signature)
    mujoco.mj_forward(target_model,target_data)
    restored=np.empty_like(state)
    mujoco.mj_getState(target_model,target_data,restored,signature)
    if not np.array_equal(state,restored):
        raise AssertionError("Full MuJoCo integration state differs after transfer")
    rng_state=deepcopy(source.unwrapped.np_random.bit_generator.state)
    target.unwrapped.np_random.bit_generator.state=rng_state
    if repr(target.unwrapped.np_random.bit_generator.state)!=repr(rng_state):
        raise AssertionError("Simulator RNG state differs after copy")
    if not np.array_equal(source_data.qpos,target_data.qpos) or not np.array_equal(source_data.qvel,target_data.qvel):
        raise AssertionError("Copied simulator state is not identical")
    source_obs=source.unwrapped._get_obs()
    target_obs=target.unwrapped._get_obs()
    if not np.allclose(source_obs,target_obs,rtol=1e-7,atol=1e-7):
        raise AssertionError("Same-state observation readback differs")
    return dict(state_sha256=digest_array(state),state_size=size,
                restored_state_sha256=digest_array(restored),
                source_time=float(source_data.time),target_time=float(target_data.time),
                scheduler_step=int(source._step),rng_state_match=True,
                observation_max_abs_difference=float(np.max(np.abs(source_obs-target_obs))),
                state_compatibility="PASS")


def continuation(env,model,initial_observation,first_action,*,seed,rep):
    """First action fixed; later stochastic prior actions use reproducible CRN."""
    rewards=[];observation=initial_observation
    first_next=None;first_reward=None;first_done=None
    for step in range(HORIZON,EPISODE_HORIZON):
        action=first_action if step==HORIZON else prior_action(
            model,observation,seed=seed*100_000+rep*10_000+step)
        observation,reward,terminated,truncated,_=env.step(action)
        rewards.append(float(reward))
        if step==HORIZON:
            first_next=np.asarray(observation).copy();first_reward=float(reward)
            first_done=bool(terminated)
        if terminated or truncated:break
    return dict(return_sample=sum(DISCOUNT**i*reward for i,reward in enumerate(rewards)),
                steps=len(rewards),first_reward=first_reward,
                first_next_observation=first_next.tolist(),
                first_terminated=first_done,terminated=bool(terminated),truncated=bool(truncated))


def nominal_mpc_bank(agent,seed):
    """New nominal Frozen-MPC reference at the same evaluation seeds as shifts."""
    import torch
    env=environment(None,seed)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    agent._prev_mean.zero_()
    observations=[];actions=[];rewards=[]
    try:
        obs,_=env.reset(seed=seed)
        observations.append(np.asarray(obs,dtype=np.float32).copy())
        with torch.no_grad():
            for step in range(EPISODE_HORIZON):
                action=agent.act(torch.as_tensor(obs,dtype=torch.float32),t0=step==0,eval_mode=True)
                action=np.asarray(action,dtype=np.float32).reshape(-1)
                obs,reward,terminated,truncated,_=env.step(action)
                actions.append(action.copy());rewards.append(float(reward))
                observations.append(np.asarray(obs,dtype=np.float32).copy())
                if terminated or truncated:break
        if len(actions)<=HORIZON:raise ValueError("Nominal MPC trajectory is too short")
        return dict(observations=np.stack(observations),actions=np.stack(actions),
                    rewards=np.asarray(rewards,dtype=np.float32),seed=seed,
                    source="nominal_frozen_closed_loop_MPC")
    finally:env.close()


def generate_condition_reference(shift,bank,model,seed,*,repetitions=REPETITIONS):
    """One shared terminal state/action, four policy-prior MC samples per branch."""
    if repetitions<2:raise ValueError("Monte-Carlo uncertainty requires repetitions")
    label="nominal" if shift is None else f"{shift[0]}-k{shift[1]:g}"
    terminal=np.asarray(bank["observations"][HORIZON]).copy()
    action_seed=seed*100+13
    first_action=prior_action(model,terminal,action_seed)
    records=[]
    for rep in range(repetitions):
        shifted=environment(shift,seed)
        nominal=environment(None,seed) if shift is not None else None
        try:
            shifted_obs=replay_prefix(shifted,bank,seed)
            if not np.allclose(shifted_obs,terminal,rtol=1e-5,atol=2e-4):
                raise ValueError("Terminal observation differs from source bank")
            state_check=None
            if nominal is not None:
                nominal.reset(seed=seed)
                for step in range(HORIZON):
                    _,_,done,truncated,_=nominal.step(bank["actions"][step])
                    if done or truncated:raise ValueError("Nominal prefix terminated")
                state_check=same_terminal_state(shifted,nominal)
                nominal_value=float(shifted.getter(nominal.unwrapped))
                shifted_value=shifted.readback()
                if np.isclose(nominal_value,shifted_value):
                    raise ValueError("Physical shift not active at terminal state")
            else:nominal_value=shifted_value=None
            shifted_return=continuation(shifted,model,shifted_obs,first_action,seed=seed,rep=rep)
            nominal_return=(continuation(nominal,model,terminal,first_action,seed=seed,rep=rep)
                            if nominal is not None else None)
            records.append(dict(condition=label,bank_seed=seed,repetition=rep,
                                terminal_observation=terminal.tolist(),terminal_action=first_action.tolist(),
                                action_seed=action_seed,policy="frozen_stochastic_policy_prior",
                                source_bank_file=bank.get("file"),source_bank_sha256=bank.get("bank_sha256"),
                                shifted_physical_readback=shifted_value,nominal_physical_readback=nominal_value,
                                state_check=state_check,shifted=shifted_return,nominal=nominal_return))
        finally:
            shifted.close()
            if nominal is not None:nominal.close()
    return records

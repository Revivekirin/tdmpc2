"""Validate finite-horizon MC continuation from a restored measured state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

from .common.reference_returns import finite_return, mc_summary
from .common.validation import (verified_trajectory, load_frozen_agent, make_environment,
                                replay_planner_prefix, write_result)
from .validate_snapshot import _restore, _snapshot


def run(*, checkpoint, bank, output, step, reference_horizon, mc_samples,
        policy, parameter=None, severity=1.0):
    import numpy as np
    import torch

    data = verified_trajectory(checkpoint, bank, nominal_only=True)
    actions, observations = data["actions"], data["observations"]
    if not 0 < step < len(actions) or not 1 <= reference_horizon <= data["horizon"]-step:
        raise ValueError("Reference horizon does not fit the collected episode")
    if mc_samples < 2 or policy not in ("mpc", "prior"):
        raise ValueError("Require at least two MC samples and a supported policy")
    if parameter is None and severity != 1.0:
        raise ValueError("A shift ratio requires a physical parameter")
    if parameter is not None and parameter not in ("torso_mass", "bthigh_damping"):
        raise ValueError("Unsupported shift parameter")
    if severity <= 0:
        raise ValueError("Shift ratio must be positive")
    seed = data["seed"]
    agent = load_frozen_agent(data["checkpoint"])
    started = time.perf_counter()
    source = make_environment(data["record"]["condition"], seed, data["horizon"])
    try:
        source.reset(seed=seed)
        replay_planner_prefix(agent, source, observations, actions, seed=seed, step=step)
        # Reproduce selection of the common initial action before independent
        # continuation RNG starts. This advances the MPC warm-start mean.
        initial_action = agent.act(torch.as_tensor(observations[step], dtype=torch.float32),
                                   t0=False, eval_mode=True).detach().cpu().numpy()
        if not np.array_equal(np.asarray(initial_action, dtype=np.float32), actions[step]):
            raise AssertionError("Initial action differs from measured bank")
        snapshot = _snapshot(source, agent)
    finally:
        source.close()

    condition = ({"schedule": "fixed", "parameter": parameter, "severity": severity}
                 if parameter is not None and severity != 1.0 else data["record"]["condition"])

    def continuation(continuation_seed):
        environment = make_environment(condition, seed, data["horizon"])
        try:
            environment.reset(seed=seed)
            for _ in range(step):
                environment.step(np.zeros_like(initial_action))
            _restore(environment, agent, snapshot)
            if (not np.array_equal(environment.unwrapped.data.qpos, snapshot["qpos"]) or
                not np.array_equal(environment.unwrapped.data.qvel, snapshot["qvel"])):
                raise AssertionError("Restored physical state differs")
            if parameter is not None and severity != 1.0 and not np.isclose(
                    environment.readback(), environment.nominal_value * severity, rtol=0, atol=1e-10):
                raise AssertionError("Shifted physical parameter differs")
            observation, reward, terminated, truncated, _ = environment.step(initial_action)
            rewards = [float(reward)]
            observations_after = [np.asarray(observation, dtype=np.float32).copy()]
            # Keep the initial state/action fixed; independently seed only the
            # stochastic continuation policy for each MC replicate.
            random.seed(continuation_seed)
            np.random.seed(continuation_seed)
            torch.manual_seed(continuation_seed)
            torch.cuda.manual_seed_all(continuation_seed)
            for _ in range(1, reference_horizon):
                if terminated or truncated:
                    break
                with torch.no_grad():
                    tensor = torch.as_tensor(observation, dtype=torch.float32)
                    if policy == "mpc":
                        action = agent.act(tensor, t0=False, eval_mode=True).detach().cpu().numpy()
                    else:
                        z = agent.model.encode(tensor.to(agent.device).unsqueeze(0), None)
                        action = agent.model.pi(z, None)[0][0].detach().cpu().numpy()
                observation, reward, terminated, truncated, _ = environment.step(action)
                rewards.append(float(reward))
                observations_after.append(np.asarray(observation, dtype=np.float32).copy())
            finite = finite_return(rewards, float(agent.discount))
            with torch.no_grad():
                final_obs = torch.as_tensor(observation, dtype=torch.float32,
                                            device=agent.device).unsqueeze(0)
                final_z = agent.model.encode(final_obs, None)
                terminal = torch.tensor([[float(terminated)]], dtype=torch.float32,
                                        device=agent.device)
                zero_reward = torch.zeros_like(terminal)
                # Exact repository target: gamma*(1-terminated)*min(two
                # target-Q heads) with an action sampled from the prior.
                terminal_td = agent._td_target(final_z, zero_reward, terminal, None)
                bootstrap_contribution = float(agent.discount)**(len(rewards)-1) * float(terminal_td.item())
            return {"continuation_seed": continuation_seed, "rewards": rewards,
                    "return": finite,
                    "terminal_bootstrap_contribution": bootstrap_contribution,
                    "terminal_bootstrap_return": finite + bootstrap_contribution,
                    "terminated": bool(terminated), "truncated": bool(truncated),
                    "observations": observations_after}
        finally:
            environment.close()

    first = continuation(seed + 1000000)
    repeated = continuation(seed + 1000000)
    if (first["rewards"] != repeated["rewards"] or
        first["terminal_bootstrap_return"] != repeated["terminal_bootstrap_return"] or any(
            not np.array_equal(a, b) for a, b in zip(first["observations"], repeated["observations"]))):
        raise AssertionError("Same-seed MC continuation failed to reproduce")
    records = [first] + [continuation(seed + 1000000 + i) for i in range(1, mc_samples)]
    summary = mc_summary([row["return"] for row in records])
    bootstrap_summary = mc_summary([row["terminal_bootstrap_return"] for row in records])
    result = {"status": "PASS", "scope": "finite_horizon_mc_reference_mechanics",
              "checkpoint_sha256": data["model_hash"],
              "bank_file_sha256": data["record"]["sha256"],
              "evaluation_seed": seed, "snapshot_step": step,
              "common_initial_action": np.asarray(initial_action).tolist(),
              "reference_policy": "frozen_mpc" if policy == "mpc" else "frozen_stochastic_prior",
              "reference_objective": "discounted_reward_sum_no_bootstrap",
              "reference_horizon": reference_horizon,
              "condition": condition,
              "mc_samples": summary["mc_samples"],
              "q_reference": summary["q_reference"],
              "mc_standard_error": summary["mc_standard_error"],
              "q_reference_terminal_bootstrap": bootstrap_summary["q_reference"],
              "terminal_bootstrap_standard_error": bootstrap_summary["mc_standard_error"],
              "rollouts": [{k: v for k, v in row.items() if k != "observations"} for row in records],
              "checks": {"same_start_state_and_action": "PASS", "same_seed_replay": "PASS",
                         "independent_continuation_seeds": "PASS",
                         "terminal_bootstrap_reference": "PASS",
                         "bootstrap_uses_repository_td_target": "PASS",
                         "td_objective_alignment": "NOT_RUN"},
              "runtime_seconds": time.perf_counter()-started}
    write_result(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--reference-horizon", type=int, default=3)
    parser.add_argument("--mc-samples", type=int, default=4)
    parser.add_argument("--policy", choices=("mpc", "prior"), default="prior")
    parser.add_argument("--parameter", choices=("torso_mass", "bthigh_damping"))
    parser.add_argument("--severity", type=float, default=1.0)
    args = parser.parse_args()
    print(json.dumps(run(checkpoint=args.checkpoint, bank=args.bank, output=args.output,
        step=args.step, reference_horizon=args.reference_horizon, mc_samples=args.mc_samples,
        policy=args.policy, parameter=args.parameter, severity=args.severity), indent=2))


if __name__ == "__main__":
    main()

"""Validate nominal MuJoCo state restoration at a mid-trajectory snapshot."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

from .common.validation import (verified_trajectory, load_frozen_agent, make_environment,
                                replay_planner_prefix, write_result)


def _elapsed(environment):
    node = environment
    while node is not None:
        if hasattr(node, "_elapsed_steps"):
            return int(node._elapsed_steps)
        node = getattr(node, "env", None)
    raise AssertionError("Gymnasium elapsed-step wrapper was not found")


def _snapshot(environment, agent):
    import numpy as np
    import torch
    raw = environment.unwrapped
    model = raw.model
    return {
        "qpos": raw.data.qpos.copy(), "qvel": raw.data.qvel.copy(),
        "body_mass": model.body_mass.copy(), "dof_damping": model.dof_damping.copy(),
        "geom_friction": model.geom_friction.copy(), "gravity": model.opt.gravity.copy(),
        "elapsed_steps": _elapsed(environment), "outer_step": int(environment._step),
        "ns_time": int(environment.env.t),
        "raw_rng": deepcopy(raw.np_random.bit_generator.state),
        "action_rng": deepcopy(environment.action_space.np_random.bit_generator.state),
        "torch_cpu_rng": torch.get_rng_state().clone(),
        "torch_cuda_rng": torch.cuda.get_rng_state(agent.device).clone(),
        "planner_mean": agent._prev_mean.detach().clone(),
    }


def _restore(environment, agent, snapshot):
    import torch
    if (_elapsed(environment), environment._step, int(environment.env.t)) != (
            snapshot["elapsed_steps"], snapshot["outer_step"], snapshot["ns_time"]):
        raise AssertionError("Cannot restore snapshot to a different wrapper time")
    raw = environment.unwrapped
    raw.set_state(snapshot["qpos"], snapshot["qvel"])
    raw.np_random.bit_generator.state = deepcopy(snapshot["raw_rng"])
    environment.action_space.np_random.bit_generator.state = deepcopy(snapshot["action_rng"])
    torch.set_rng_state(snapshot["torch_cpu_rng"])
    torch.cuda.set_rng_state(snapshot["torch_cuda_rng"], agent.device)
    agent._prev_mean.copy_(snapshot["planner_mean"])


def _assert_snapshot_equal(left, right):
    import numpy as np
    import torch
    for name in ("qpos", "qvel", "body_mass", "dof_damping", "geom_friction", "gravity"):
        if not np.array_equal(left[name], right[name]):
            raise AssertionError(f"Snapshot {name} differs")
    for name in ("elapsed_steps", "outer_step", "ns_time", "raw_rng", "action_rng"):
        if repr(left[name]) != repr(right[name]):
            raise AssertionError(f"Snapshot {name} differs")
    for name in ("torch_cpu_rng", "torch_cuda_rng", "planner_mean"):
        if not torch.equal(left[name], right[name]):
            raise AssertionError(f"Snapshot {name} differs")


def run(*, checkpoint, bank, output, step):
    import numpy as np
    data = verified_trajectory(checkpoint, bank, nominal_only=True)
    checkpoint, record, model_hash = data["checkpoint"], data["record"], data["model_hash"]
    actions, observations, rewards = data["actions"], data["observations"], data["rewards"]
    if not 0 < step < len(actions)-1:
        raise ValueError("Choose an interior snapshot step")
    horizon, seed = data["horizon"], data["seed"]
    started = time.perf_counter()
    agent = load_frozen_agent(checkpoint)

    def environment():
        return make_environment(record["condition"], seed, horizon)

    source_env = environment()
    target_env = environment()
    try:
        for env in (source_env, target_env):
            env.reset(seed=seed)
        replay_planner_prefix(agent, source_env, observations, actions, seed=seed,
                              step=step, companions=(target_env,))
        snapshot = _snapshot(source_env, agent)
        if np.array_equal(snapshot["qpos"], target_env.unwrapped.data.qpos):
            raise AssertionError("Target state unexpectedly matches source; restore was not challenged")
        _restore(target_env, agent, snapshot)
        _assert_snapshot_equal(snapshot, _snapshot(target_env, agent))
        for i in range(step, len(actions)):
            source_obs, source_reward, source_done, source_truncated, _ = source_env.step(actions[i])
            target_obs, target_reward, target_done, target_truncated, _ = target_env.step(actions[i])
            if (not np.allclose(source_obs, target_obs, rtol=0, atol=1e-6) or
                abs(source_reward-target_reward) > 1e-7 or
                source_done != target_done or source_truncated != target_truncated or
                not np.allclose(source_obs, observations[i+1], rtol=0, atol=1e-5) or
                abs(source_reward-float(rewards[i])) > 1e-7):
                raise AssertionError(f"Restored trajectory diverged at transition {i}")
    finally:
        source_env.close()
        target_env.close()
    result = {"status": "PASS", "scope": "nominal_same_condition_state_restore",
              "checkpoint_sha256": model_hash, "bank_file_sha256": record["sha256"],
              "seed": seed, "snapshot_step": step,
              "continuation_steps": len(actions)-step,
              "checks": {"qpos_qvel": "PASS", "physics_parameters": "PASS",
                         "elapsed_and_wrapper_time": "PASS", "rng_state": "PASS",
                         "planner_state": "PASS", "restored_trajectory": "PASS",
                         "cross_condition_restore": "NOT_RUN", "mc_reference": "NOT_RUN"},
              "runtime_seconds": time.perf_counter()-started}
    write_result(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(checkpoint=args.checkpoint, bank=args.bank,
                         output=args.output, step=args.step), indent=2))


if __name__ == "__main__":
    main()

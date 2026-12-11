"""Restore one nominal physical state into two identically shifted simulators."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .common.validation import (verified_trajectory, load_frozen_agent, make_environment,
                                replay_planner_prefix, write_result)
from .validate_snapshot import _elapsed, _restore, _snapshot


def run(*, checkpoint, bank, output, step, parameter, severity, continuation_steps):
    import numpy as np

    if parameter not in ("torso_mass", "bthigh_damping") or severity <= 0 or severity == 1:
        raise ValueError("Require a nonnominal torso mass or back-thigh damping ratio")
    data = verified_trajectory(checkpoint, bank, nominal_only=True)
    checkpoint, record, model_hash = data["checkpoint"], data["record"], data["model_hash"]
    actions, observations = data["actions"], data["observations"]
    if not 0 < step < len(actions) or continuation_steps < 1 or step + continuation_steps > len(actions):
        raise ValueError("Snapshot/continuation exceeds the measured trajectory")
    horizon, seed = data["horizon"], data["seed"]
    started = time.perf_counter()
    agent = load_frozen_agent(checkpoint)
    source = make_environment(record["condition"], seed, horizon)
    shifted_condition = {"schedule": "fixed", "parameter": parameter, "severity": severity}
    shifted = [make_environment(shifted_condition, seed, horizon) for _ in range(2)]
    try:
        source.reset(seed=seed)
        for env in shifted:
            env.reset(seed=seed)
        replay_planner_prefix(agent, source, observations, actions, seed=seed,
                              step=step, companions=shifted)
        snapshot = _snapshot(source, agent)
        for env in shifted:
            expected = env.nominal_value * severity
            if not np.isclose(env.readback(), expected, rtol=0, atol=1e-10):
                raise AssertionError("Shifted physical parameter was not applied")
            _restore(env, agent, snapshot)
            if (not np.array_equal(env.unwrapped.data.qpos, snapshot["qpos"]) or
                not np.array_equal(env.unwrapped.data.qvel, snapshot["qvel"]) or
                _elapsed(env) != step or int(env.env.t) != step or env._step != step):
                raise AssertionError("Matched physical state or wrapper time differs")
            if not np.isclose(env.readback(), expected, rtol=0, atol=1e-10):
                raise AssertionError("Restore overwrote shifted physical parameter")
        _, nominal_reward, _, _, _ = source.step(actions[step])
        first_shift_reward = None
        for i in range(step, step + continuation_steps):
            outcome = [env.step(actions[i]) for env in shifted]
            left, right = outcome
            if (not np.array_equal(left[0], right[0]) or left[1:4] != right[1:4] or
                not np.isclose(shifted[0].readback(), shifted[1].readback(), rtol=0, atol=1e-10)):
                raise AssertionError(f"Shifted continuation is not reproducible at {i}")
            if i == step:
                first_shift_reward = float(left[1])
    finally:
        source.close()
        for env in shifted:
            env.close()
    result = {"status": "PASS", "scope": "matched_state_cross_condition_replay",
              "checkpoint_sha256": model_hash, "bank_file_sha256": record["sha256"],
              "seed": seed, "snapshot_step": step, "parameter": parameter,
              "severity": severity, "continuation_steps": continuation_steps,
              "nominal_first_reward": float(nominal_reward),
              "shifted_first_reward": first_shift_reward,
              "first_reward_difference": first_shift_reward-float(nominal_reward),
              "checks": {"matched_qpos_qvel": "PASS", "shifted_parameter_readback": "PASS",
                         "elapsed_and_wrapper_time": "PASS", "shifted_replay_reproducibility": "PASS",
                         "mc_reference": "NOT_RUN"},
              "runtime_seconds": time.perf_counter()-started}
    write_result(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--parameter", choices=("torso_mass", "bthigh_damping"), required=True)
    parser.add_argument("--severity", type=float, required=True)
    parser.add_argument("--continuation-steps", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(checkpoint=args.checkpoint, bank=args.bank, output=args.output,
                         step=args.step, parameter=args.parameter, severity=args.severity,
                         continuation_steps=args.continuation_steps), indent=2))


if __name__ == "__main__":
    main()

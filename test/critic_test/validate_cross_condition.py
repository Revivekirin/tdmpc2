"""Restore one nominal physical state into two identically shifted simulators."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

from .audit import ROOT
from .collect_trajectory_bank import digest
from .validate_snapshot import _elapsed, _restore, _snapshot


def run(*, checkpoint, bank, output, step, parameter, severity, continuation_steps):
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "tdmpc2"))
    from envs.nsgym.halfcheetah import HalfCheetah
    from envs.nsgym.severity import SeverityHalfCheetah
    from research.dynamics_shift.checkpoint_control_runner import load_agent
    from research.dynamics_shift.evaluation_bank import bank_index, bank_provenance, load_trajectory

    if parameter not in ("torso_mass", "bthigh_damping") or severity <= 0 or severity == 1:
        raise ValueError("Require a nonnominal torso mass or back-thigh damping ratio")
    checkpoint, bank, output = Path(checkpoint).resolve(strict=True), Path(bank).resolve(strict=True), Path(output)
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    model_hash = digest(checkpoint / "model.pt")
    if model_hash != metadata.get("model_sha256") or bank_provenance(bank)["expected_checkpoint_sha256"] != model_hash:
        raise ValueError("Checkpoint/bank provenance mismatch")
    nominal = [r for r in bank_index(bank) if r["condition"].get("schedule") == "nominal"]
    if len(nominal) != 1:
        raise ValueError("Expected exactly one nominal trajectory")
    record = nominal[0]
    trajectory = load_trajectory(bank, record)
    actions, observations = trajectory["actions"], trajectory["observations"]
    if not 0 < step < len(actions) or continuation_steps < 1 or step + continuation_steps > len(actions):
        raise ValueError("Snapshot/continuation exceeds the measured trajectory")
    horizon = int(json.loads((bank / "manifest.json").read_text())["horizon"])
    seed = int(record["seed"])
    started = time.perf_counter()
    agent = load_agent(checkpoint / "model.pt", checkpoint)
    source = HalfCheetah(mode="nominal", seed=seed, max_episode_steps=horizon)
    shifted = [SeverityHalfCheetah(parameter=parameter, severity=severity, schedule="fixed",
                                  seed=seed, max_episode_steps=horizon) for _ in range(2)]
    try:
        source.reset(seed=seed)
        for env in shifted:
            env.reset(seed=seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        agent._prev_mean.zero_()
        for i in range(step):
            planned = agent.act(torch.as_tensor(observations[i], dtype=torch.float32),
                                t0=i == 0, eval_mode=True).detach().cpu().numpy()
            if not np.array_equal(np.asarray(planned, dtype=np.float32), actions[i]):
                raise AssertionError(f"Frozen planner replay mismatch at {i}")
            source.step(actions[i])
            for env in shifted:
                env.step(np.zeros_like(actions[i]))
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
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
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

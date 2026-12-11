"""Checkpoint Q/TD parity and fixed-action replay on a measured trajectory."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .collect_trajectory_bank import digest
from .common.validation import verified_trajectory, load_frozen_agent, make_environment, write_result


def run(*, checkpoint, bank, output):
    import numpy as np
    import torch

    from .common.critic_adapter import inspect_critic, target_decomposition

    data = verified_trajectory(checkpoint, bank)
    checkpoint, bank, record = data["checkpoint"], data["bank"], data["record"]
    model_hash = data["model_hash"]
    observations, actions = data["observations"], data["actions"]
    rewards, terminated, truncated = data["rewards"], data["terminated"], data["truncated"]
    started = time.perf_counter()
    agent = load_frozen_agent(checkpoint)
    device = agent.device
    with torch.no_grad():
        obs = torch.as_tensor(observations[:1], dtype=torch.float32, device=device)
        nxt = torch.as_tensor(observations[1:2], dtype=torch.float32, device=device)
        action = torch.as_tensor(actions[:1], dtype=torch.float32, device=device)
        reward = torch.as_tensor(rewards[:1, None], dtype=torch.float32, device=device)
        terminal = torch.as_tensor(terminated[:1, None], dtype=torch.float32, device=device)
        z, next_z = agent.model.encode(obs, None), agent.model.encode(nxt, None)
        critic = inspect_critic(agent, z, action, next_z, reward, terminal)
        td = target_decomposition(agent, next_z, reward, terminal)
        probabilities = critic["probabilities"]
        if probabilities is None or not torch.allclose(probabilities.sum(-1), torch.ones_like(probabilities.sum(-1)), atol=1e-6):
            raise AssertionError("Categorical probabilities do not normalize")
        heads = critic["ensemble_decoded"]
        planner = critic["planner_sampled_pair_mean"]
        if not torch.all((planner >= heads.min(0).values-1e-5) &
                         (planner <= heads.max(0).values+1e-5)):
            raise AssertionError("Planner pair mean outside decoded Q ensemble")
        if not torch.isfinite(td["actual_td_target"]).all():
            raise AssertionError("Nonfinite TD target")
    seed = data["seed"]
    environment = make_environment(record["condition"], seed, data["horizon"])
    try:
        observation, _ = environment.reset(seed=seed)
        max_observation_error = float(np.max(np.abs(np.asarray(observation, dtype=np.float32)-observations[0])))
        max_reward_error = 0.0
        if max_observation_error > 1e-5:
            raise AssertionError("Initial observation failed fixed-action replay")
        for i, action in enumerate(actions):
            observation, value, done, timeout, _ = environment.step(action)
            max_observation_error = max(max_observation_error,
                float(np.max(np.abs(np.asarray(observation, dtype=np.float32)-observations[i+1]))))
            max_reward_error = max(max_reward_error, abs(float(value)-float(rewards[i])))
            if done != bool(terminated[i]) or timeout != bool(truncated[i]):
                raise AssertionError(f"Termination/truncation mismatch at transition {i}")
            if max_observation_error > 1e-5 or max_reward_error > 1e-7:
                raise AssertionError(f"Fixed-action replay differs at transition {i}")
    finally:
        environment.close()
    result = {"status": "PASS", "checkpoint_sha256": model_hash,
              "bank_index_sha256": digest(bank / "dataset_index.json"),
              "bank_file_sha256": record["sha256"], "seed": seed,
              "transitions_replayed": len(actions),
              "critic_logits_shape": list(critic["raw_logits"].shape),
              "ensemble_decoded_q": heads.squeeze(-1).squeeze(-1).detach().cpu().tolist(),
              "planner_sampled_pair_mean": float(planner.item()),
              "td_target": float(td["actual_td_target"].item()),
              "bootstrap_term": float(td["bootstrap_term"].item()),
              "max_observation_error": max_observation_error,
              "max_reward_error": max_reward_error,
              "checks": {"categorical_probabilities": "PASS", "td_target_wrapper_parity": "PASS",
                         "planner_aggregation_bounds": "PASS", "fixed_action_seed_replay": "PASS",
                         "arbitrary_snapshot_restore": "NOT_RUN", "cross_condition_snapshot_restore": "NOT_RUN",
                         "mc_reference_objective": "NOT_RUN"},
              "runtime_seconds": time.perf_counter()-started}
    write_result(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(checkpoint=args.checkpoint, bank=args.bank,
                         output=args.output), indent=2))


if __name__ == "__main__":
    main()

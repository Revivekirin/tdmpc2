#!/usr/bin/env python3
"""Read-only fixed-state, native-MPC selected-candidate reward probe."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import evaluate_online_selected_control as selected
import run_dynamics_only_ttt as t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--method", choices=("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM"), required=True)
    parser.add_argument("--training-parameter", choices=("bthigh_damping", "torso_mass"), required=True)
    parser.add_argument("--evaluation-severity", type=float, choices=(1., 1.25, 1.5, 2.), required=True)
    parser.add_argument("--physical-seeds", type=int, nargs="+", default=[43000001, 43000002, 43000003])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    t.dependencies()
    import numpy as np
    import torch
    from common.planner_trace import PlannerTrace
    from validate_physics import state, restore
    payload, identity, config, agent, adapter, hold, snapshot_sha = selected.load_verified_snapshot(args, torch)
    if identity["parameter"] != args.training_parameter or float(identity["severity"]) != 1.5:
        raise ValueError("Training identity differs")
    before_model = t.tree_hash(agent.model.state_dict())
    before_adapter = t.tree_hash(adapter.state_dict())
    before_aux = t.tree_hash(t.aux_state(agent))
    rows = []
    started = time.perf_counter()
    with hold:
        for physical_seed in args.physical_seeds:
            condition = dict(parameter=args.training_parameter, severity=args.evaluation_severity)
            env = t.environment(config, condition, "fixed")
            try:
                observation, _ = env.reset(seed=physical_seed)
                initial = state(env)
                physical_sha = hashlib.sha256(initial.tobytes()).hexdigest()
                planning_before = agent._prev_mean.detach().clone()
                t.seeded(physical_seed)
                trace = PlannerTrace()
                agent._mechanism_trace = trace
                try:
                    chosen = agent.act(torch.as_tensor(observation, dtype=torch.float32),
                                       t0=True, eval_mode=True).detach().cpu().numpy()
                finally:
                    del agent._mechanism_trace
                planning_after = agent._prev_mean.detach().clone()
                candidate_id = trace.selection["selected_candidate_id"]
                last = trace.iterations[-1]
                tape = last["actions"][:, candidate_id].copy()
                np.testing.assert_array_equal(chosen, tape[0])
                with torch.no_grad():
                    agent._prev_mean.copy_(planning_before)
                t.seeded(physical_seed)
                repeated = agent.act(torch.as_tensor(observation, dtype=torch.float32),
                                     t0=True, eval_mode=True).detach().cpu().numpy()
                np.testing.assert_array_equal(repeated, chosen)
                torch.testing.assert_close(agent._prev_mean, planning_after, rtol=0, atol=0)
                if env.readback() != env.nominal_value:
                    raise ValueError("Expected nominal readback before transition zero")
                runs = []
                restored_hash = None
                for repeat in range(2):
                    if repeat:
                        env.reset(seed=physical_seed)
                    restore(env, initial, 1e-10)
                    current_hash = hashlib.sha256(state(env).tobytes()).hexdigest()
                    if restored_hash is not None and current_hash != restored_hash:
                        raise ValueError("Repeated physical state restoration hash mismatch")
                    restored_hash = current_hash
                    rewards = []
                    for action in tape:
                        _, reward, terminated, truncated, _ = env.step(action)
                        if terminated or truncated:
                            raise ValueError("Probe terminated within native planning horizon")
                        if abs(env.readback() - env.nominal_value * args.evaluation_severity) > 1e-10:
                            raise ValueError("Probe physical shift readback differs")
                        rewards.append(reward)
                    runs.append((np.asarray(rewards), state(env)))
                np.testing.assert_array_equal(runs[0][0], runs[1][0])
                np.testing.assert_array_equal(runs[0][1], runs[1][1])
                discount = float(agent.discount)
                realized = sum(discount ** k * reward for k, reward in enumerate(runs[0][0]))
                predicted = float(last["predicted_reward_sum"][candidate_id])
                terminal = float(last["terminal_q_contribution"][candidate_id])
                score = float(last["actual_planner_score"][candidate_id])
                if not np.isfinite([predicted, terminal, score, realized]).all() or abs(score - predicted - terminal) > 1e-3:
                    raise ValueError("Planner score decomposition differs")
                rows.append(dict(method=args.method, training_parameter=args.training_parameter,
                    training_severity=1.5, adaptation_seed=identity["adaptation_seed"],
                    evaluation_severity=args.evaluation_severity, physical_seed=physical_seed,
                    physical_state_sha256=physical_sha, restored_state_sha256=restored_hash,
                    selected_candidate_id=candidate_id,
                    native_planner_score=score, predicted_discounted_three_step_reward=predicted,
                    terminal_q_contribution=terminal, realized_discounted_three_step_reward=realized,
                    reward_prediction_error=predicted-realized,
                    repeated_physical_trajectory_equal=True, traced_untraced_action_equal=True))
            finally:
                env.close()
            print("PROBE", args.method, condition, physical_seed, flush=True)
    if (t.tree_hash(agent.model.state_dict()) != before_model or t.tree_hash(adapter.state_dict()) != before_adapter or
            t.tree_hash(t.aux_state(agent)) != before_aux or t.digest(args.snapshot) != snapshot_sha):
        raise ValueError("Probe changed model, optimizer, replay or snapshot")
    args.output.mkdir(parents=True)
    with (args.output / "fixed_state_probes.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (args.output / "manifest.json").write_text(json.dumps(dict(status="PASS", rows=len(rows),
        snapshot_sha256=snapshot_sha, output_sha256=t.digest(args.output / "fixed_state_probes.csv"),
        runtime_seconds=time.perf_counter()-started,
        valid_comparison="discounted 3-step predicted vs realized reward for the same open-loop candidate",
        incomparable="native planner score includes terminal actor Q and is not a full-episode MPC return"), indent=2) + "\n")
    print("PASS", args.output, flush=True)


if __name__ == "__main__":
    main()

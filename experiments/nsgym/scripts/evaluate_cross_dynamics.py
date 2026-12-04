#!/usr/bin/env python3
"""Read-only cross-physics MPC rollout and post-hoc critic diagnostic."""

import argparse
import csv
import json
from pathlib import Path
import time

import evaluate_online_selected_control as selected
import run_dynamics_only_ttt as t


def write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def critic_values(agent, observations, actions, torch):
    """Decode all Q heads after rollout; no random Q-head sampling during MPC."""
    from common import math as tdmath
    result = []
    with torch.inference_mode():
        for start in range(0, len(actions), 256):
            obs = torch.as_tensor(observations[start:start + 256], dtype=torch.float32, device=agent.device)
            act = torch.as_tensor(actions[start:start + 256], dtype=torch.float32, device=agent.device)
            z = agent.model.encode(obs, None)
            logits = agent.model.Q(z, act, None, return_type="all")
            decoded = tdmath.two_hot_inv(logits, agent.cfg).squeeze(-1)
            if not torch.isfinite(decoded).all():
                raise ValueError("Nonfinite decoded Q")
            result.extend(decoded.mean(0).detach().cpu().tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="Omit for Frozen")
    parser.add_argument("--method", choices=("Frozen", "D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM"), required=True)
    parser.add_argument("--training-parameter", choices=("bthigh_damping", "torso_mass"), required=True)
    parser.add_argument("--training-severity", type=float, default=1.5)
    parser.add_argument("--adaptation-seed", type=int, default=0)
    parser.add_argument("--evaluation-severity", type=float, choices=(1., 1.25, 1.5, 2.), required=True)
    parser.add_argument("--evaluation-seed-count", type=int, choices=(3, 20), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if args.method == "Frozen" and args.snapshot or args.method != "Frozen" and not args.snapshot:
        parser.error("Only adaptive methods take a snapshot")
    if args.method != "Frozen" and args.adaptation_seed not in (42000001, 42000002, 42000003):
        parser.error("Expected one of the three adaptation seeds")
    if args.training_severity != 1.5:
        parser.error("Registered training severity is 1.5")
    t.dependencies()
    import torch
    from research.dynamics_shift.cross_dynamics import discounted_return_to_go, q_diagnostics
    started = time.perf_counter()
    nominal_sha = t.digest(args.checkpoint / "model.pt")
    if nominal_sha != t.SHA:
        raise ValueError("Nominal checkpoint SHA differs")
    snapshot_sha = None
    if args.method == "Frozen":
        agent, _ = t.load_agent(argparse.Namespace(checkpoint=args.checkpoint, synthetic=False))
        config = t.configuration(argparse.Namespace(config=t.DEFAULT, command="evaluate"))
        adapter = t.make_adapter(agent, config, "frozen", 0)
        hold = adapter.held_out()
    else:
        payload, identity, config, agent, adapter, hold, snapshot_sha = selected.load_verified_snapshot(args, torch)
        if (identity["parameter"] != args.training_parameter or
                float(identity["severity"]) != args.training_severity or
                identity["adaptation_seed"] != args.adaptation_seed):
            raise ValueError("Snapshot training identity differs")
        if payload["checkpoint_sha256"] != nominal_sha:
            raise ValueError("Initial checkpoint differs")
    before_model = t.tree_hash(agent.model.state_dict())
    before_adapter = t.tree_hash(adapter.state_dict())
    before_aux = t.tree_hash(t.aux_state(agent))
    discount = float(agent.discount)
    if not 0 < discount < 1:
        raise ValueError("Invalid native discount")
    condition = dict(parameter=args.training_parameter, severity=args.evaluation_severity)
    episodes, transitions = [], []
    with hold:
        for seed in range(43000001, 43000001 + args.evaluation_seed_count):
            t.seeded(seed)
            env = t.environment(config, condition, "fixed")
            try:
                trajectory = list(t.rollout(agent, adapter, config, condition, "fixed", seed, env, 0, False))
                steps = [item[0] for item in trajectory]
                observations = trajectory[-1][1][:-1]
                actions = trajectory[-1][2]
                if len(steps) != 1000 or len(observations) != len(actions) or not steps[-1]["truncated"] or steps[-1]["terminated"]:
                    raise ValueError("Expected exact 1000-transition truncation")
                expected = env.nominal_value * args.evaluation_severity
                if any(abs(row["actual_parameter"] - expected) > 1e-10 for row in steps):
                    raise ValueError("Evaluation physics readback differs")
                q = critic_values(agent, observations, actions, torch)
                g = discounted_return_to_go([row["reward"] for row in steps], discount)
                for step, predicted, realized in zip(steps, q, g):
                    transitions.append(dict(method=args.method, training_parameter=args.training_parameter,
                        training_severity=args.training_severity, adaptation_seed=args.adaptation_seed,
                        evaluation_severity=args.evaluation_severity, evaluation_seed=seed, t=step["t"],
                        reward=step["reward"], q_ensemble_mean=predicted, mc_return_to_go=realized))
                diagnostics = q_diagnostics(q, g)
                episodes.append(dict(method=args.method, training_parameter=args.training_parameter,
                    training_severity=args.training_severity, adaptation_seed=args.adaptation_seed,
                    evaluation_severity=args.evaluation_severity, evaluation_seed=seed,
                    episode_return=sum(row["reward"] for row in steps), discounted_return=float(g[0]),
                    mean_velocity=sum(row["velocity"] for row in steps) / len(steps),
                    control_cost=sum(row["control_cost"] for row in steps), episode_length=len(steps),
                    action_saturation=sum(row["action_component_saturation"] for row in steps) / len(steps),
                    actuator_force_saturation=(sum(row["actuator_force_saturation"] for row in steps if row["actuator_force_saturation"] is not None) /
                        sum(row["actuator_force_saturation"] is not None for row in steps)) if any(row["actuator_force_saturation"] is not None for row in steps) else None,
                    actual_parameter=expected, **{f"q_{key}": value for key, value in diagnostics.items()}))
            finally:
                env.close()
            print(f"EVAL {args.method} {condition} adaptation={args.adaptation_seed} seed={seed}", flush=True)
    if (t.tree_hash(agent.model.state_dict()) != before_model or t.tree_hash(adapter.state_dict()) != before_adapter or
            t.tree_hash(t.aux_state(agent)) != before_aux or
            (args.snapshot and t.digest(args.snapshot) != snapshot_sha)):
        raise ValueError("Evaluation mutated model, optimizer, replay or snapshot")
    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output / "episodes.csv", episodes)
    write_rows(args.output / "critic_transitions.csv", transitions)
    manifest = dict(status="PASS", method=args.method, training_condition=dict(parameter=args.training_parameter,
        severity=args.training_severity), evaluation_condition=condition,
        adaptation_seed=args.adaptation_seed, evaluation_seeds=[r["evaluation_seed"] for r in episodes],
        nominal_checkpoint_sha256=nominal_sha, snapshot_sha256=snapshot_sha,
        episodes_sha256=t.digest(args.output / "episodes.csv"),
        critic_transitions_sha256=t.digest(args.output / "critic_transitions.csv"),
        optimizer_steps=0, replay_writes=0, state_unchanged=True,
        q_definition="arithmetic mean of all online categorical Q heads, decoded by two_hot_inv",
        mc_definition="unbootstrapped discounted return-to-go under replanning MPC; zero value at episode truncation",
        q_policy_target_mismatch="Q trained with actor/target-Q TD convention, realized returns use replanning MPC",
        planner="native TDMPC2.act", runtime_seconds=time.perf_counter() - started)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print("PASS", args.output, flush=True)


if __name__ == "__main__":
    main()

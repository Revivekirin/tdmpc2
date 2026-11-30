#!/usr/bin/env python3
"""Write task-resolved A/B/C/D configs; does not start adaptation."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from research.dynamics_shift.matrix import resolve_objective_matrix


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("halfcheetah", "reacher"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rollout-horizon", type=int, default=3)
    parser.add_argument("--temporal-discount", type=float, default=.5)
    parser.add_argument("--normalization-mode", choices=("horizon", "valid_steps"), default="horizon")
    args = parser.parse_args(argv)
    if args.task == "halfcheetah":
        import run_dynamics_q as runner
        task_config, _ = runner.configuration()
        source = runner.DEFAULT
    else:
        import run_reacher_dynamics_q as runner
        task_config, _ = runner.contract()
        source = runner.DEFAULT
    matrix = resolve_objective_matrix(task_config, rollout_horizon=args.rollout_horizon,
                                      temporal_discount=args.temporal_discount,
                                      normalization_mode=args.normalization_mode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for cell, config in matrix.items():
        destination = args.output_dir / f"{args.task}-{cell}.json"
        if destination.exists():
            raise FileExistsError(destination)
        if cell == "A":
            # The historical runner adds task metadata to its source config.
            payload = json.loads(source.read_text())
        elif args.task == "reacher":
            payload = json.loads(source.read_text())
            for key in ("dynamics_objective", "critic_objective", "rollout_horizon",
                        "temporal_discount", "normalization_mode", "q_gradient_input"):
                payload[key] = config[key]
        else:
            payload = json.loads(source.read_text())
            for key in ("dynamics_objective", "critic_objective", "rollout_horizon",
                        "temporal_discount", "normalization_mode", "q_gradient_input"):
                payload[key] = config[key]
        destination.write_text(json.dumps(payload, indent=2) + "\n")
        result[cell] = dict(path=str(destination), task=args.task,
                            dynamics=config.get("dynamics_objective", "one_step_dynamics_consistency"),
                            critic=config.get("critic_objective", "replay_encoded_critic"),
                            transitions=config["transitions"], episode_horizon=config["horizon"],
                            adaptation_seeds=config["adaptation_seeds"], evaluation_seeds=config["evaluation_seeds"],
                            conditions=len(config["conditions"]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

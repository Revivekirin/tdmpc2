#!/usr/bin/env python3
"""Bind objective selectors to the preserved historical Reacher task runner."""

import hashlib
from pathlib import Path
import sys

import run_reacher_dynamics_q as historical

ROOT = Path(__file__).resolve().parents[3]
OBJECTIVE_KEYS = ("dynamics_objective", "critic_objective", "rollout_horizon",
                  "temporal_discount", "normalization_mode", "q_gradient_input")
ORIGINAL_CONTRACT = historical.contract


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contract(path=historical.DEFAULT):
    config, base = ORIGINAL_CONTRACT(path)
    binding = historical.r.read(path)
    for key in OBJECTIVE_KEYS:
        if key in binding:
            config[key] = binding[key]
    if "dynamics_objective" in config or "critic_objective" in config:
        from research.dynamics_shift.objectives import DynamicsObjectiveConfig
        DynamicsObjectiveConfig.from_mapping(config)
        config["research_source_hashes"] = {
            str(relative): sha256(ROOT / relative) for relative in (
                "tdmpc2/research/dynamics_shift/objectives.py",
                "tdmpc2/research/dynamics_shift/dynamics_critic.py",
                "experiments/nsgym/scripts/run_reacher_objective_matrix.py",
            )
        }
    return config, base


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tdmpc2"))
    historical.contract = contract
    historical.main()

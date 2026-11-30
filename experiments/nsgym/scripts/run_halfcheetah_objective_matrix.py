#!/usr/bin/env python3
"""Bind objective provenance to the preserved historical HalfCheetah runner."""

import hashlib
from pathlib import Path
import sys

import run_dynamics_q as historical

ROOT = Path(__file__).resolve().parents[3]
ORIGINAL_CONFIGURATION = historical.configuration


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration(path=historical.DEFAULT):
    config, reference = ORIGINAL_CONFIGURATION(path)
    if "dynamics_objective" in config or "critic_objective" in config:
        from research.dynamics_shift.objectives import DynamicsObjectiveConfig
        DynamicsObjectiveConfig.from_mapping(config)
        config["research_source_hashes"] = {
            str(relative): sha256(ROOT / relative) for relative in (
                "tdmpc2/research/dynamics_shift/objectives.py",
                "tdmpc2/research/dynamics_shift/dynamics_critic.py",
                "experiments/nsgym/scripts/run_halfcheetah_objective_matrix.py",
            )
        }
    return config, reference


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tdmpc2"))
    historical.configuration = configuration
    historical.main()

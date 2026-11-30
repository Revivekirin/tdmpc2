#!/usr/bin/env python3
"""Bind objective provenance to the preserved historical HalfCheetah runner."""

import hashlib
import argparse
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


def select_audit_identity(identities, parameter, severity, seed):
    """Let the unchanged historical audit verify one complete pilot stream."""
    selected = [row for row in identities if
                (row['parameter'], float(row['severity']), row['adaptation_seed']) ==
                (parameter, severity, seed)]
    if len(selected) != 1:
        raise ValueError('Pilot audit selector must identify exactly one configured stream')
    return selected


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tdmpc2"))
    historical.configuration = configuration
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('command', nargs='?')
    probe.add_argument('--parameter')
    probe.add_argument('--severity', type=float)
    probe.add_argument('--seed', type=int)
    selected, _ = probe.parse_known_args()
    if selected.command == 'audit' and any(value is not None for value in
            (selected.parameter, selected.severity, selected.seed)):
        if not all(value is not None for value in
                   (selected.parameter, selected.severity, selected.seed)):
            probe.error('Pilot audit requires --parameter, --severity and --seed together')
        original_identities = historical.identities
        historical.identities = lambda config: select_audit_identity(
            original_identities(config), selected.parameter, selected.severity, selected.seed)
    historical.main()

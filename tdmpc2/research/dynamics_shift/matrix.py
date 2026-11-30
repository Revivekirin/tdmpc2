"""Resolve the four objective cells from one task-specific experiment contract."""

from copy import deepcopy
from typing import Any, Mapping

from .objectives import DynamicsObjectiveConfig


OBJECTIVE_CELLS = {
    "A": ("one_step_dynamics_consistency", "replay_encoded_critic"),
    "B": ("one_step_dynamics_consistency", "imagined_multi_position_critic"),
    "C": ("multi_step_imagined_dynamics_consistency", "replay_encoded_critic"),
    "D": ("multi_step_imagined_dynamics_consistency", "imagined_multi_position_critic"),
}


def resolve_objective_matrix(task_contract: Mapping[str, Any], *, rollout_horizon: int,
                             temporal_discount: float, normalization_mode: str) -> dict[str, dict]:
    """Preserve every task, shift, optimizer, seed and budget field of the source.

    A deliberately retains its historical dictionary byte-for-byte after a
    deep copy. B/C/D add only objective selectors and temporal loss settings.
    The critic factor jointly changes latent source and supervision positions.
    """
    base = deepcopy(dict(task_contract))
    if any(key in base for key in ("dynamics_objective", "critic_objective",
                                   "rollout_horizon", "temporal_discount", "normalization_mode")):
        raise ValueError("Matrix source must be the historical one-step task contract")
    if base.get("task", "nsgym-halfcheetah") not in ("nsgym-halfcheetah", "reacher"):
        raise ValueError("Only HalfCheetah and Reacher are in scope")
    result = {"A": base}
    for cell in ("B", "C", "D"):
        dynamics, critic = OBJECTIVE_CELLS[cell]
        config = deepcopy(base)
        config.update(dynamics_objective=dynamics, critic_objective=critic,
                      rollout_horizon=rollout_horizon, temporal_discount=temporal_discount,
                      normalization_mode=normalization_mode)
        if critic == "imagined_multi_position_critic":
            config["q_gradient_input"] = "detached_imagined_latent_per_position"
        DynamicsObjectiveConfig.from_mapping(config)
        if rollout_horizon > config["horizon"]:
            raise ValueError("Objective rollout exceeds the task episode horizon")
        result[cell] = config
    return result

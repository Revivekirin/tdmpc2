"""Paired physical transition metrics with fixed reference normalization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def paired_transition_metrics(nominal_states: np.ndarray, shifted_states: np.ndarray,
                              nominal_actions: np.ndarray, shifted_actions: np.ndarray,
                              reference_scales: Mapping[str, np.ndarray],
                              components: Mapping[str, slice]) -> dict[str, Any]:
    """Require matched initial state and actions before comparing successor states."""
    if nominal_states.shape != shifted_states.shape or nominal_states.ndim != 2:
        raise ValueError("Physical state arrays have incompatible shapes")
    if nominal_actions.shape != shifted_actions.shape or (
            nominal_actions.ndim != 2 or len(nominal_states) != len(nominal_actions) + 1):
        raise ValueError("Action and state trajectories have incompatible lengths")
    if not np.array_equal(nominal_actions, shifted_actions):
        raise ValueError("Paired physical probes require identical actions")
    if not np.allclose(nominal_states[0], shifted_states[0], rtol=0, atol=1e-10):
        raise ValueError("Paired physical probes require the same initial state")
    if not np.isfinite(nominal_states).all() or not np.isfinite(shifted_states).all():
        raise ValueError("Nonfinite physical trajectory")
    difference = shifted_states[1:] - nominal_states[1:]
    result: dict[str, Any] = {}
    for name, columns in components.items():
        values = difference[:, columns]
        scale = np.asarray(reference_scales[name])
        if values.shape[-1] != scale.size or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Invalid fixed physical normalization")
        result[name] = dict(rms=float(np.sqrt(np.mean(values ** 2))),
                            normalized_rms=float(np.sqrt(np.mean((values / scale) ** 2))),
                            final_norm=float(np.linalg.norm(values[-1])))
    return result

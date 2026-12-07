"""Fixed-bank latent transition errors for caller-selected trajectory starts."""

from __future__ import annotations

from typing import Iterable
import math

import torch


def latent_horizon_mse(model, observations: torch.Tensor, actions: torch.Tensor,
                       starts: Iterable[int], horizons: Iterable[int]) -> list[dict]:
    """Compare autoregressive predictions to encoded real successors."""
    if observations.ndim != 2 or actions.ndim != 2 or observations.shape[0] != actions.shape[0] + 1:
        raise ValueError("Expected observations [T+1,D] and actions [T,A]")
    positions = list(starts)
    requested = sorted(set(horizons))
    if not positions or not requested or requested[0] < 1:
        raise ValueError("Provide starts and positive horizons")
    if any(type(start) is not int or start < 0 or start + requested[-1] > len(actions)
           for start in positions):
        raise ValueError("Prediction horizon exceeds a bank trajectory")
    records = []
    with torch.no_grad():
        for start in positions:
            latent = model.encode(observations[start:start + 1], None)
            for horizon in range(1, requested[-1] + 1):
                latent = model.next(latent, actions[start + horizon - 1:start + horizon], None)
                if horizon in requested:
                    target = model.encode(observations[start + horizon:start + horizon + 1], None)
                    mse = float((latent - target).square().mean())
                    if not math.isfinite(mse):
                        raise ValueError("Nonfinite latent prediction error")
                    records.append(dict(start=start, horizon=horizon,
                                        latent_mse=mse))
    return records

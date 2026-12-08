"""Fixed-bank latent transition errors for caller-selected trajectory starts."""

from __future__ import annotations

from typing import Iterable
import math

import torch


def latent_horizon_mse(model, observations: torch.Tensor, actions: torch.Tensor,
                       starts: Iterable[int], horizons: Iterable[int],
                       encoded_observations: torch.Tensor | None = None) -> list[dict]:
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
    if encoded_observations is not None and (encoded_observations.ndim != 2 or
            encoded_observations.shape[0] != observations.shape[0] or
            encoded_observations.device != observations.device):
        raise ValueError("Encoded bank observations must match observations on the same device")
    records = []
    with torch.no_grad():
        for start in positions:
            latent = (model.encode(observations[start:start + 1], None)
                      if encoded_observations is None else encoded_observations[start:start + 1].clone())
            for horizon in range(1, requested[-1] + 1):
                latent = model.next(latent, actions[start + horizon - 1:start + horizon], None)
                if horizon in requested:
                    target = (model.encode(observations[start + horizon:start + horizon + 1], None)
                              if encoded_observations is None else
                              encoded_observations[start + horizon:start + horizon + 1])
                    mse = float((latent - target).square().mean())
                    if not math.isfinite(mse):
                        raise ValueError("Nonfinite latent prediction error")
                    records.append(dict(start=start, horizon=horizon,
                                        latent_mse=mse))
    return records


def latent_horizon_mse_batched(model, trajectories: Iterable[tuple[torch.Tensor, torch.Tensor]],
                               *, start_stride: int, horizons: Iterable[int]) -> list[list[dict]]:
    """Evaluate the same per-start MSE for several trajectories in one model batch."""
    banks = list(trajectories)
    requested = sorted(set(horizons))
    if not banks or start_stride < 1 or not requested or requested[0] < 1:
        raise ValueError("Provide trajectories, positive stride and horizons")
    positions = []
    for index, (observations, actions) in enumerate(banks):
        if (observations.ndim != 2 or actions.ndim != 2 or
                observations.shape[0] != actions.shape[0] + 1 or
                observations.device != actions.device):
            raise ValueError("Expected matching observations and actions on one device")
        if len(actions) < requested[-1]:
            raise ValueError("Prediction horizon exceeds a bank trajectory")
        positions.extend((index, start) for start in
                         range(0, len(actions) - requested[-1] + 1, start_stride))
    if not positions:
        raise ValueError("No valid prediction starts")
    records = [[] for _ in banks]
    with torch.no_grad():
        initial = torch.cat([banks[index][0][start:start + 1]
                             for index, start in positions])
        latent = model.encode(initial, None)
        for horizon in range(1, requested[-1] + 1):
            action = torch.cat([banks[index][1][start + horizon - 1:start + horizon]
                                for index, start in positions])
            latent = model.next(latent, action, None)
            if horizon not in requested:
                continue
            target_observations = torch.cat([
                banks[index][0][start + horizon:start + horizon + 1]
                for index, start in positions])
            target = model.encode(target_observations, None)
            errors = (latent - target).square().mean(dim=1).tolist()
            for (index, start), mse in zip(positions, errors):
                if not math.isfinite(mse):
                    raise ValueError("Nonfinite latent prediction error")
                records[index].append(dict(start=start, horizon=horizon, latent_mse=mse))
    for rows in records:
        rows.sort(key=lambda row: (row["start"], row["horizon"]))
    return records

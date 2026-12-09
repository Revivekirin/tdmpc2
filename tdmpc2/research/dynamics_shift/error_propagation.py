"""Held-out latent error propagation with teacher forcing and local sensitivity."""

from __future__ import annotations

import math
from typing import Iterable

import torch


HORIZONS = (1, 3, 5, 10, 20)


def sampled_jacobian_spectral_norm(model, latent: torch.Tensor, action: torch.Tensor,
                                   *, iterations: int, seed: int) -> float:
    """Power-iteration estimate of ||J_z f||_2 at one observed latent/action pair."""
    if iterations < 1 or latent.ndim != 2 or latent.shape[0] != 1:
        raise ValueError("Require a single latent and positive iteration count")
    with torch.enable_grad():
        point = latent.detach().clone().requires_grad_(True)
        action = action.detach()
        output = model.next(point, action, None)
        generator = torch.Generator(device=point.device).manual_seed(seed)
        direction = torch.randn(point.shape, generator=generator,
                                dtype=point.dtype, device=point.device)
        direction = direction / direction.norm()
        for _ in range(iterations):
            _, tangent = torch.autograd.functional.jvp(
                lambda value: model.next(value, action, None),
                (point,), (direction,), create_graph=False)
            adjoint = torch.autograd.grad(output, point, grad_outputs=tangent.detach(),
                                         retain_graph=True)[0]
            norm = adjoint.norm()
            if norm <= 1e-12:
                return 0.0
            direction = (adjoint / norm).detach()
        _, tangent = torch.autograd.functional.jvp(
            lambda value: model.next(value, action, None),
            (point,), (direction,), create_graph=False)
        estimate = float(tangent.norm())
    if not math.isfinite(estimate):
        raise ValueError("Nonfinite local Jacobian estimate")
    return estimate


def propagation_rows(model, true_latents: torch.Tensor, actions: torch.Tensor,
                     starts: Iterable[int], *, max_horizon: int = 20) -> list[dict]:
    """Measure each step of an autoregressive rollout against encoded observations."""
    positions = list(starts)
    if (true_latents.ndim != 2 or actions.ndim != 2 or
            len(true_latents) != len(actions) + 1 or max_horizon < 1 or
            not positions or any(start < 0 or start + max_horizon > len(actions)
                                 for start in positions)):
        raise ValueError("Invalid latent trajectory, actions or rollout starts")
    rows = []
    with torch.no_grad():
        for start in positions:
            predicted = true_latents[start:start + 1].clone()
            previous_error = 0.0
            for horizon in range(1, max_horizon + 1):
                action = actions[start + horizon - 1:start + horizon]
                actual_previous = true_latents[start + horizon - 1:start + horizon]
                actual_next = true_latents[start + horizon:start + horizon + 1]
                teacher_next = model.next(actual_previous, action, None)
                predicted_next = model.next(predicted, action, None)
                teacher_error = teacher_next - actual_next
                rollout_error = predicted_next - actual_next
                teacher_l2 = float(teacher_error.norm())
                rollout_l2 = float(rollout_error.norm())
                dynamics_l2 = float((predicted_next - teacher_next).norm())
                slack = teacher_l2 + dynamics_l2 - rollout_l2
                if not all(math.isfinite(value) for value in
                           (teacher_l2, rollout_l2, dynamics_l2, slack)):
                    raise ValueError("Nonfinite propagation metric")
                if slack < -1e-5:
                    raise AssertionError("Triangle bound violated beyond numerical tolerance")
                rows.append(dict(start=start, horizon=horizon,
                    teacher_forced_mse=float(teacher_error.square().mean()),
                    rollout_mse=float(rollout_error.square().mean()),
                    teacher_forced_l2=teacher_l2, rollout_error_l2=rollout_l2,
                    dynamics_induced_l2=dynamics_l2,
                    previous_error_l2=previous_error,
                    empirical_secant_gain=(dynamics_l2 / previous_error
                                           if previous_error > 0 else None),
                    triangle_slack=slack))
                predicted = predicted_next
                previous_error = rollout_l2
    return rows

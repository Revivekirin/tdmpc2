"""Predictor-only, layer-relative parameter sensitivity measurements."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Callable

import torch


@dataclass(frozen=True)
class PredictorGeometry:
    """d(delta)^2 = mean_l (||delta_l||_2 / scale_l)^2.

    Each named predictor parameter tensor is a layer. The floor fixes the
    geometry for zero or near-zero tensors; scales never change during a trial.
    """

    names: tuple[str, ...]
    scales: tuple[float, ...]
    floor_per_element: float = 1e-3

    @classmethod
    def from_model(cls, model, floor_per_element: float = 1e-3):
        if not math.isfinite(floor_per_element) or floor_per_element <= 0:
            raise ValueError("Positive finite scale floor required")
        entries = list(model._dynamics.named_parameters())
        if not entries:
            raise ValueError("Predictor has no parameters")
        return cls(tuple(name for name, _ in entries), tuple(
            max(float(p.detach().double().norm()), floor_per_element * math.sqrt(p.numel()))
            for _, p in entries), floor_per_element)

    @classmethod
    def raw_euclidean(cls, model):
        """Fixed scales making distance(delta) exactly ||delta||_2."""
        entries = list(model._dynamics.named_parameters())
        if not entries:
            raise ValueError("Predictor has no parameters")
        scale = 1 / math.sqrt(len(entries))
        return cls(tuple(name for name, _ in entries), tuple(scale for _ in entries))

    def parameters(self, model):
        entries = list(model._dynamics.named_parameters())
        if tuple(name for name, _ in entries) != self.names:
            raise ValueError("Predictor parameter layout changed")
        return [p for _, p in entries]

    def distance(self, delta) -> float:
        if len(delta) != len(self.scales):
            raise ValueError("Perturbation layout changed")
        return math.sqrt(sum((float(d.detach().double().norm()) / s) ** 2
                             for d, s in zip(delta, self.scales)) / len(delta))

    def verify(self, delta, radius: float, *, boundary: bool = False) -> float:
        if not math.isfinite(radius) or radius < 0:
            raise ValueError("Radius must be finite and nonnegative")
        actual = self.distance(delta)
        if not math.isfinite(actual) or actual > radius + max(1e-8, radius * 1e-5):
            raise ValueError("Perturbation exceeds declared radius")
        if boundary and abs(actual - radius) > max(1e-8, radius * 1e-5):
            raise ValueError("Perturbation is not on radius boundary")
        return actual

    def random_direction(self, model, seed: int):
        """Unit distance direction, sampled without changing global RNG."""
        params = self.parameters(model)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        draws = [torch.randn(p.shape, generator=generator, dtype=torch.float64) for p in params]
        norm = math.sqrt(sum(float(x.square().sum()) for x in draws) / len(draws))
        if norm == 0:
            raise ValueError("Zero random direction")
        return tuple((x * (s / norm)).to(device=p.device, dtype=p.dtype)
                     for x, s, p in zip(draws, self.scales, params))

    def gradient_measurement(self, model, loss: Callable[[], torch.Tensor]):
        """Return base loss, geometry dual norm, and detached predictor gradient."""
        params = self.parameters(model)
        flags = [p.requires_grad for p in params]
        try:
            for p in params:
                p.requires_grad_(True)
            with torch.enable_grad():
                value = loss()
                grads = torch.autograd.grad(value, params, allow_unused=False)
        finally:
            for p, flag in zip(params, flags):
                p.requires_grad_(flag)
        dual = math.sqrt(len(params) * sum(
            (s * float(g.detach().double().norm())) ** 2
            for s, g in zip(self.scales, grads)))
        return float(value.detach()), dual, tuple(g.detach().clone() for g in grads)

    def gradient_norm(self, model, loss: Callable[[], torch.Tensor]) -> tuple[float, float]:
        """Return base loss and dual norm dL/d(radius) in this geometry."""
        value, dual, _ = self.gradient_measurement(model, loss)
        return value, dual


@contextmanager
def predictor_perturbation(model, geometry: PredictorGeometry, delta, radius: float):
    """Apply an in-radius perturbation and restore predictor state exactly."""
    params = geometry.parameters(model)
    geometry.verify(delta, radius)
    before = [p.detach().clone() for p in params]
    flags = [p.requires_grad for p in params]
    try:
        for p, change in zip(params, delta):
            if change.shape != p.shape or change.device != p.device or change.dtype != p.dtype:
                raise ValueError("Perturbation tensor layout changed")
        scale = 1.0
        with torch.no_grad():
            for _ in range(32):
                for p, original, change in zip(params, before, delta):
                    p.copy_(original + scale * change)
                applied = tuple(p.detach() - original for p, original in zip(params, before))
                actual = geometry.distance(applied)
                if not math.isfinite(actual):
                    raise ValueError("Nonfinite applied perturbation")
                if actual <= radius + max(1e-8, radius * 1e-5):
                    break
                # Rounding at the parameter dtype can enlarge the applied step.
                scale *= min(0.99, 0.99 * radius / actual)
            else:
                raise ValueError("Cannot apply perturbation within declared radius")
        geometry.verify(applied, radius)
        yield applied
    finally:
        with torch.no_grad():
            for p, original in zip(params, before):
                p.copy_(original)
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)
        if any(not torch.equal(p.detach(), original) for p, original in zip(params, before)):
            raise AssertionError("Predictor restoration failed")


def maximize_loss(model, geometry: PredictorGeometry, loss: Callable[[], torch.Tensor],
                  radius: float, *, steps: int = 10, starts: int = 2,
                  seed: int = 0, step_fraction: float = 0.25, trace: list[dict] | None = None):
    """Projected gradient ascent in scaled coordinates; returns best sampled delta.

    This is a finite-compute calibration-bank maximum, not a global optimum.
    """
    geometry.verify([torch.zeros_like(p) for p in geometry.parameters(model)], radius)
    if steps < 1 or starts < 1 or not math.isfinite(step_fraction) or step_fraction <= 0:
        raise ValueError("Positive steps, starts and step fraction required")
    params = geometry.parameters(model)
    flags = [p.requires_grad for p in params]
    best_delta = tuple(torch.zeros_like(p) for p in params)
    try:
        for p in params:
            p.requires_grad_(True)
        with torch.enable_grad():
            best_loss = float(loss().detach())
        if not math.isfinite(best_loss):
            raise ValueError("Nonfinite calibration loss")
        for start in range(starts):
            direction = geometry.random_direction(model, seed + start)
            delta = [radius * d for d in direction]
            for iteration in range(steps + 1):
                with predictor_perturbation(model, geometry, delta, radius) as applied:
                    actual_radius = geometry.distance(applied)
                    for p in params:
                        p.requires_grad_(True)
                    with torch.enable_grad():
                        value = loss()
                        grads = torch.autograd.grad(value, params) if iteration < steps else None
                    score = float(value.detach())
                if not math.isfinite(score):
                    raise ValueError("Nonfinite calibration loss")
                if score > best_loss:
                    best_loss = score
                    best_delta = tuple(d.detach().clone() for d in delta)
                if trace is not None:
                    trace.append(dict(start=start, iteration=iteration,
                                      calibration_loss=score, best_calibration_loss=best_loss,
                                      actual_radius=actual_radius))
                if iteration == steps or radius == 0:
                    continue
                scaled_gradient = [s * g.detach().double() for s, g in zip(geometry.scales, grads)]
                norm = math.sqrt(sum(float(g.square().sum()) for g in scaled_gradient) / len(params))
                if norm == 0:
                    break
                # q_l = delta_l / scale_l, with mean_l ||q_l||^2 <= radius^2.
                q = [d.detach().double() / s + radius * step_fraction * g / norm
                     for d, s, g in zip(delta, geometry.scales, scaled_gradient)]
                distance = math.sqrt(sum(float(x.square().sum()) for x in q) / len(q))
                factor = min(1.0, radius / distance) if distance else 1.0
                delta = [(x * factor * s).to(device=p.device, dtype=p.dtype)
                         for x, s, p in zip(q, geometry.scales, params)]
                geometry.verify(delta, radius)
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)
    geometry.verify(best_delta, radius)
    return best_delta, best_loss

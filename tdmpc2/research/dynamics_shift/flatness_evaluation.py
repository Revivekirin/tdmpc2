"""Read-only, predictor-only loss measurements on verified transition banks."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .checkpoints import file_sha256, model_hashes
from .evaluation import evaluate_fixed_bank, require_bank
from .flatness import PredictorGeometry, maximize_loss, predictor_perturbation


def _bank_arrays(path: Path, sha256: str):
    require_bank(path, sha256)
    with np.load(path, allow_pickle=False) as source:
        observations = np.asarray(source["observations"], dtype=np.float32)
        actions = np.asarray(source["actions"], dtype=np.float32)
        if len(observations) != len(actions) + 1 or not len(actions):
            raise ValueError("Invalid transition alignment")
        for name in ("terminated", "truncated"):
            if name in source and (len(source[name]) != len(actions) or np.any(source[name][:-1])):
                raise ValueError(f"Bank crosses an unaligned {name} boundary")
    if not (np.isfinite(observations).all() and np.isfinite(actions).all()):
        raise ValueError("Nonfinite bank values")
    require_bank(path, sha256)
    return observations, actions


def _batch_loss(model, observations, actions, next_observations):
    reference = next(model.parameters())
    obs = torch.as_tensor(observations, device=reference.device, dtype=reference.dtype)
    act = torch.as_tensor(actions, device=reference.device, dtype=reference.dtype)
    nxt = torch.as_tensor(next_observations, device=reference.device, dtype=reference.dtype)
    with torch.no_grad():
        z = model.encode(obs, None).detach()
        target = model.encode(nxt, None).detach()
    return (model.next(z, act, None) - target).square().mean(dim=-1)


def score_bank(model, path: Path, sha256: str, *, batch_size: int = 256):
    """One-step fixed-encoder latent MSE per transition."""
    if batch_size < 1:
        raise ValueError("Positive batch size required")
    with torch.no_grad():
        return evaluate_fixed_bank(path, sha256, lambda o, a, n:
            _batch_loss(model, o, a, n).detach().cpu().numpy(), batch_size=batch_size)


def differentiable_bank_loss(model, path: Path, sha256: str,
                             *, batch_size: int = 256) -> Callable[[], torch.Tensor]:
    """Validate bank once; callback retains predictor gradients and detached targets."""
    if batch_size < 1:
        raise ValueError("Positive batch size required")
    obs, actions = _bank_arrays(Path(path), sha256)

    def loss():
        total = None
        for start in range(0, len(actions), batch_size):
            end = min(start + batch_size, len(actions))
            term = _batch_loss(model, obs[start:end], actions[start:end], obs[start + 1:end + 1]).sum()
            total = term if total is None else total + term
        return total / len(actions)

    return loss


def first_order_pair(model, geometry: PredictorGeometry, path: Path, sha256: str,
                     delta, *, batch_size: int = 256) -> dict[str, float]:
    """Exact ± losses and first-order prediction for one fixed bank and delta.

    The symmetric even response is a finite-difference curvature contribution,
    not a Hessian eigenvalue or a proof of a local minimum.
    """
    radius = geometry.distance(delta)
    geometry.verify(delta, radius)
    loss = differentiable_bank_loss(model, path, sha256, batch_size=batch_size)
    base_gradient_loss, dual, gradient = geometry.gradient_measurement(model, loss)
    linear = sum(float((g.detach().double() * d.detach().double()).sum())
                 for g, d in zip(gradient, delta))
    base = score_bank(model, path, sha256, batch_size=batch_size).latent_mse
    with predictor_perturbation(model, geometry, delta, radius):
        plus = score_bank(model, path, sha256, batch_size=batch_size).latent_mse
    with predictor_perturbation(model, geometry, tuple(-d for d in delta), radius):
        minus = score_bank(model, path, sha256, batch_size=batch_size).latent_mse
    odd = (plus - minus) / 2
    even = (plus + minus) / 2 - base
    return dict(radius=radius, base_loss=base, base_gradient_loss=base_gradient_loss,
                geometry_gradient_norm=dual, first_order_term=linear,
                plus_loss=plus, minus_loss=minus,
                plus_change=plus-base, minus_change=minus-base,
                odd_response=odd, even_response=even,
                odd_nonlinear_residual=odd-linear,
                first_order_bound=dual*radius)


def evaluate_flatness(controller, descriptor, calibration: tuple[Path, str],
                      banks: list[tuple[str, Path, str]], radii: list[float], *,
                      directions: int = 8, seed: int = 0, steps: int = 10,
                      starts: int = 2, batch_size: int = 256,
                      ascent_trace: list[dict] | None = None):
    """Return paired rows, preserving this checkpoint's own downstream model."""
    model = controller.model
    if descriptor.task != "nsgym-halfcheetah" or not banks or directions < 1:
        raise ValueError("HalfCheetah banks and positive direction count required")
    calibration_path, calibration_sha = calibration
    if any(path.resolve() == calibration_path.resolve() or sha == calibration_sha
           for _, path, sha in banks):
        raise ValueError("Calibration and held-out banks must be distinct")
    if len({label for label, _, _ in banks}) != len(banks):
        raise ValueError("Duplicate bank labels")
    for _, path, sha in banks:
        _bank_arrays(path, sha)
    loss = differentiable_bank_loss(model, calibration_path, calibration_sha,
                                    batch_size=batch_size)
    geometry = PredictorGeometry.from_model(model)
    baseline_hashes = model_hashes(model)
    if baseline_hashes != controller.component_hashes:
        raise ValueError("Controller changed since composition")
    source_sha = file_sha256(descriptor.path)
    if source_sha != descriptor.source_sha256:
        raise ValueError("Checkpoint changed before evaluation")
    base_calibration, gradient_norm = geometry.gradient_norm(model, loss)
    base = {label: score_bank(model, path, sha, batch_size=batch_size)
            for label, path, sha in banks}
    rows = []
    fixed = {key: value for key, value in baseline_hashes.items()
             if key not in ("model", "dynamics")}

    def record(kind, radius, direction_id, sign, delta, calibration_value=None):
        geometry.verify(delta, radius)
        before_predictor = [p.detach().clone() for p in geometry.parameters(model)]
        with predictor_perturbation(model, geometry, delta, radius):
            actual = geometry.verify([p.detach() - before for p, before in
                                      zip(geometry.parameters(model), before_predictor)], radius)
            hashes = model_hashes(model)
            if any(hashes[key] != value for key, value in fixed.items()):
                raise AssertionError("Nonpredictor component changed")
            for label, path, sha in banks:
                result = score_bank(model, path, sha, batch_size=batch_size)
                rows.append(dict(checkpoint_sha256=source_sha,
                    nominal_sha256=descriptor.nominal_sha256,
                    checkpoint_format=descriptor.format,
                    encoder_sha256=baseline_hashes["encoder"],
                    predictor_sha256=baseline_hashes["dynamics"],
                    bank=label, bank_path=str(path.resolve()), bank_sha256=sha,
                    calibration_bank_sha256=calibration_sha,
                    samples=result.samples, perturbation_kind=kind,
                    radius=radius, actual_radius=actual,
                    direction=direction_id, sign=sign, rng_seed=seed,
                    base_loss=base[label].latent_mse,
                    perturbed_loss=result.latent_mse,
                    signed_loss_change=result.latent_mse-base[label].latent_mse,
                    gradient_sensitivity=gradient_norm,
                    base_calibration_loss=base_calibration,
                    optimized_calibration_loss=calibration_value))
        if model_hashes(model) != baseline_hashes:
            raise AssertionError("Model not restored")

    zeros = tuple(torch.zeros_like(p) for p in geometry.parameters(model))
    record("baseline", 0.0, -1, 0, zeros)
    for radius in radii:
        geometry.verify(zeros, radius)
        if radius == 0:
            continue
        for direction_id in range(directions):
            direction = geometry.random_direction(model, seed + direction_id)
            for sign in (-1, 1):
                delta = tuple(sign * radius * x for x in direction)
                record("random", radius, direction_id, sign, delta)
        trace = [] if ascent_trace is not None else None
        delta, optimum = maximize_loss(model, geometry, loss, radius,
                                      steps=steps, starts=starts, seed=seed + directions,
                                      trace=trace)
        if ascent_trace is not None:
            ascent_trace.extend(dict(radius=radius, **point) for point in trace)
        record("optimized", radius, -1, 1, delta, optimum)
    if (file_sha256(descriptor.path) != source_sha or model_hashes(model) != baseline_hashes
            or require_bank(calibration_path, calibration_sha) != calibration_path):
        raise AssertionError("Source or model changed during evaluation")
    return rows

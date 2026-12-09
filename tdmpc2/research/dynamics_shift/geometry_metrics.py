"""Geometry primitives for a caller-supplied differentiable loss and parameters."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Callable, Iterable

import torch


def _parameters(parameters: Iterable[torch.nn.Parameter]) -> list[torch.nn.Parameter]:
    result = list(parameters)
    if not result or any(not parameter.requires_grad for parameter in result):
        raise ValueError("Provide nonempty trainable parameters")
    return result


def flat(values: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.cat([value.reshape(-1) for value in values])


def gradient(loss: Callable[[], torch.Tensor],
             parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    params = _parameters(parameters)
    result = torch.autograd.grad(loss(), params, allow_unused=False)
    return flat(result)


def hvp(loss: Callable[[], torch.Tensor], parameters: Iterable[torch.nn.Parameter],
        vector: torch.Tensor) -> torch.Tensor:
    params = _parameters(parameters)
    first = torch.autograd.grad(loss(), params, create_graph=True, allow_unused=False)
    g = flat(first)
    if vector.shape != g.shape:
        raise ValueError("HVP vector shape differs from parameter layout")
    second = torch.autograd.grad(torch.dot(g, vector), params, allow_unused=False)
    return flat(second).detach()


def lanczos_extremes(loss: Callable[[], torch.Tensor],
                     parameters: Iterable[torch.nn.Parameter],
                     iterations: int = 20, seed: int = 0) -> dict[str, float]:
    params = _parameters(parameters)
    size = sum(p.numel() for p in params)
    if iterations < 1:
        raise ValueError("iterations must be positive")
    generator = torch.Generator(device=params[0].device).manual_seed(seed)
    q = torch.randn(size, device=params[0].device, dtype=params[0].dtype, generator=generator)
    q /= q.norm()
    basis: list[torch.Tensor] = []
    alpha: list[torch.Tensor] = []
    beta: list[torch.Tensor] = []
    for _ in range(min(iterations, size)):
        z = hvp(loss, params, q)
        if basis:
            z -= beta[-1] * basis[-1]
        a = torch.dot(q, z)
        z -= a * q
        # Reorthogonalization matters for nearly repeated eigenvalues.
        for old in basis:
            z -= torch.dot(old, z) * old
        basis.append(q)
        alpha.append(a)
        b = z.norm()
        if b <= 1e-10:
            break
        beta.append(b)
        q = z / b
    diag = torch.stack(alpha)
    tri = torch.diag(diag)
    if len(alpha) > 1:
        side = torch.stack(beta[:len(alpha) - 1])
        tri += torch.diag(side, 1) + torch.diag(side, -1)
    values, vectors = torch.linalg.eigh(tri)
    maximum = float(values[-1])
    minimum = float(values[0])
    residual = float(beta[-1]) if len(beta) == len(alpha) else 0.0
    return dict(maximum_eigenvalue=maximum, minimum_eigenvalue=minimum,
                maximum_positive_eigenvalue=max(0.0, maximum),
                largest_magnitude_eigenvalue=minimum if abs(minimum) > abs(maximum) else maximum,
                maximum_residual_estimate=residual * abs(float(vectors[-1, -1])),
                minimum_residual_estimate=residual * abs(float(vectors[-1, 0])),
                iterations=len(alpha))


def lanczos_top_eigenpair(loss: Callable[[], torch.Tensor],
                          parameters: Iterable[torch.nn.Parameter], *,
                          iterations: int = 20, seed: int = 0,
                          relative_tolerance: float = 1e-3) -> tuple[dict, torch.Tensor]:
    """Matrix-free maximum algebraic Ritz pair with residual history.

    The result is a finite-iteration estimate, not a certified eigenvalue.
    Reorthogonalization and a true final HVP residual guard against a misleading
    tridiagonal-only convergence claim.
    """
    params = _parameters(parameters)
    if iterations < 1 or relative_tolerance <= 0:
        raise ValueError("Invalid Lanczos budget or tolerance")
    size = sum(p.numel() for p in params)
    generator = torch.Generator(device=params[0].device).manual_seed(seed)
    q = torch.randn(size, device=params[0].device, dtype=params[0].dtype, generator=generator)
    q /= q.norm()
    basis = []
    alpha = []
    beta = []
    history = []
    candidate = q
    for iteration in range(min(iterations, size)):
        z = hvp(loss, params, q)
        if beta:
            z = z - beta[-1] * basis[-1]
        a = torch.dot(q, z)
        z = z - a * q
        for old in basis:
            z = z - torch.dot(old, z) * old
        basis.append(q)
        alpha.append(a)
        b = z.norm()
        tri = torch.diag(torch.stack(alpha))
        if beta:
            side = torch.stack(beta)
            tri = tri + torch.diag(side, 1) + torch.diag(side, -1)
        values, vectors = torch.linalg.eigh(tri)
        lam = values[-1]
        candidate = sum((vectors[k, -1] * basis[k] for k in range(len(basis))),
                        torch.zeros_like(q))
        candidate = candidate / candidate.norm()
        residual_estimate = float(b * vectors[-1, -1].abs())
        relative = residual_estimate / max(abs(float(lam)), 1e-12)
        history.append(dict(iteration=iteration + 1, maximum_ritz=float(lam),
                            residual_estimate=residual_estimate,
                            relative_residual_estimate=relative))
        if b <= 1e-10 or relative <= relative_tolerance:
            break
        beta.append(b)
        q = z / b
    true_residual = float((hvp(loss, params, candidate) - lam * candidate).norm())
    relative_true = true_residual / max(abs(float(lam)), 1e-12)
    return (dict(maximum_algebraic_eigenvalue=float(lam),
                 maximum_positive_eigenvalue=max(0.0, float(lam)),
                 residual_l2=true_residual, relative_residual=relative_true,
                 iterations=len(history), converged=relative_true <= relative_tolerance,
                 history=history), candidate.detach())


@contextmanager
def temporary_perturbation(parameters: Iterable[torch.nn.Parameter], delta: torch.Tensor):
    params = list(parameters)
    originals = [p.detach().clone() for p in params]
    if delta.numel() != sum(p.numel() for p in params):
        raise ValueError("Perturbation shape differs from parameter layout")
    offset = 0
    try:
        with torch.no_grad():
            for parameter in params:
                count = parameter.numel()
                parameter.add_(delta[offset:offset + count].reshape_as(parameter))
                offset += count
        yield
    finally:
        with torch.no_grad():
            for parameter, original in zip(params, originals):
                parameter.copy_(original)
        if any(not torch.equal(parameter.detach(), original)
               for parameter, original in zip(params, originals)):
            raise AssertionError("Parameter restoration failed")


def random_direction(parameters: Iterable[torch.nn.Parameter], seed: int) -> torch.Tensor:
    params = list(parameters)
    first = params[0]
    generator = torch.Generator(device=first.device).manual_seed(seed)
    direction = torch.randn(sum(p.numel() for p in params), device=first.device,
                            dtype=first.dtype, generator=generator)
    norm = direction.norm()
    if norm == 0:
        raise ValueError("Random direction has zero norm")
    return direction / norm


def zeroth_order_sharpness(loss: Callable[[], torch.Tensor],
                          parameters: Iterable[torch.nn.Parameter],
                          radius: float, directions: int = 16, seed: int = 0) -> dict[str, float]:
    params = _parameters(parameters)
    if not math.isfinite(radius) or radius < 0 or directions < 1:
        raise ValueError("Invalid radius or direction count")
    baseline = float(loss().detach())
    increases = []
    for index in range(directions):
        direction = random_direction(params, seed + index)
        with temporary_perturbation(params, radius * direction):
            increases.append(float(loss().detach()) - baseline)
    return dict(radius=radius, max_loss_increase=max(increases),
                mean_loss_increase=sum(increases) / len(increases),
                baseline_loss=baseline)


def first_order_sharpness(loss: Callable[[], torch.Tensor],
                          parameters: Iterable[torch.nn.Parameter], radius: float,
                          directions: int = 16, seed: int = 0) -> dict[str, float]:
    """Estimate max ||grad L(theta + delta)||^2 inside an L2 ball.

    The centre and sampled boundary directions are evaluated; this is a finite
    search estimate, not the exact supremum.
    """
    params = _parameters(parameters)
    if not math.isfinite(radius) or radius < 0 or directions < 1:
        raise ValueError("Invalid radius or direction count")
    baseline = float(gradient(loss, params).square().sum())
    candidates = [baseline]
    if radius:
        for index in range(directions):
            direction = random_direction(params, seed + index)
            with temporary_perturbation(params, radius * direction):
                candidates.append(float(gradient(loss, params).square().sum()))
    return dict(radius=radius, max_gradient_norm_squared=max(candidates),
                baseline_gradient_norm_squared=baseline,
                searched_directions=directions if radius else 0)

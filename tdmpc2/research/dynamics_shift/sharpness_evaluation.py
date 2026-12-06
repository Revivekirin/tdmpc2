"""Matched-bank predictor sharpness in raw Euclidean coordinates."""

from __future__ import annotations

import math
import torch

from .checkpoints import model_hashes
from .flatness import PredictorGeometry, maximize_loss, predictor_perturbation
from .flatness_evaluation import differentiable_bank_loss


def measure(model, bank_path, bank_sha256, radii, *, seed=17, starts=2, steps=10,
            batch_size=256):
    """Finite-budget lower bounds on loss and gradient-norm maxima."""
    geometry = PredictorGeometry.raw_euclidean(model)
    loss = differentiable_bank_loss(model, bank_path, bank_sha256, batch_size=batch_size)
    before = model_hashes(model)
    base, grad_norm = geometry.gradient_norm(model, loss)
    params = geometry.parameters(model)

    def gradient_square():
        flags = [p.requires_grad for p in params]
        try:
            for p in params:
                p.requires_grad_(True)
            with torch.enable_grad():
                value = loss()
                grads = torch.autograd.grad(value, params, create_graph=True)
                return sum(g.square().sum() for g in grads)
        finally:
            for p, flag in zip(params, flags):
                p.requires_grad_(flag)

    rows = []
    for radius in radii:
        if radius < 0 or not math.isfinite(radius):
            raise ValueError("Finite nonnegative evaluation radii required")
        delta_loss, best_loss = maximize_loss(model, geometry, loss, radius,
            seed=seed, starts=starts, steps=steps)
        delta_grad, best_gradient_square = maximize_loss(model, geometry,
            gradient_square, radius, seed=seed, starts=starts, steps=steps)
        with predictor_perturbation(model, geometry, delta_loss, radius) as applied_loss:
            loss_perturbation_norm = geometry.distance(applied_loss)
            measured_loss = float(loss().detach())
        with predictor_perturbation(model, geometry, delta_grad, radius) as applied_gradient:
            gradient_perturbation_norm = geometry.distance(applied_gradient)
            measured_gradient_square = float(gradient_square().detach())
        if abs(measured_loss - best_loss) > max(1e-6, 1e-4 * abs(best_loss)):
            raise ValueError("Loss-maximizing perturbation did not reproduce its score")
        if abs(measured_gradient_square - best_gradient_square) > max(1e-5, 1e-4 * abs(best_gradient_square)):
            raise ValueError("Gradient-maximizing perturbation did not reproduce its score")
        if model_hashes(model) != before:
            raise AssertionError("Sharpness measurement changed model weights")
        rows.append(dict(geometry="raw_euclidean", evaluation_radius=radius,
            base_loss=base, gradient_norm=grad_norm,
            finite_radius_loss_increase=max(0., best_loss - base),
            first_order_sharpness=max(grad_norm ** 2, best_gradient_square),
            loss_perturbation_norm=loss_perturbation_norm,
            gradient_perturbation_norm=gradient_perturbation_norm,
            inner_maximum="estimated", starts=starts, ascent_steps=steps, perturbation_seed=seed))
    return rows

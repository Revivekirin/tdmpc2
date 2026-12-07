"""Predictor-only Adam and raw Euclidean SAM+Adam updates.

The Adam branch intentionally follows the historical adapter operation order.
"""
from dataclasses import dataclass
import time

import torch


@dataclass
class PredictorUpdateTrace:
    loss: float
    preclip_norm: float
    displacement_norm: float
    raw_gradient_norm: float
    clipped_gradient_norm: float
    sam_gradient_norm: float | None
    epsilon_norm: float
    update_cosine: float | None
    wall_time: float
    optimizer_steps: int
    displacement: torch.Tensor | None = None
    perturbed_loss: float | None = None
    raw_sam_gradient_cosine: float | None = None
    parameter_norm: float | None = None
    restoration_status: str = "NOT_APPLICABLE"


def predictor_step(params, optimizer, loss_closure, *, strategy="adam", sam_radius=0.,
                   consistency_coef=1., clip_norm=10., capture_displacement=False,
                   synchronize_timing=False):
    """Execute one predictor update; ``loss_closure`` must use a fixed batch.

    A failed SAM second pass restores the parameters and does not advance Adam.
    The optimizer must contain exactly ``params``; all other model components
    should be frozen by the caller, as in ``DynamicsAdaptation``.
    """
    if strategy not in ("adam", "sam_adam") or not 0 <= sam_radius < float("inf"):
        raise ValueError("Invalid predictor strategy or SAM radius")
    if not 0 < consistency_coef < float("inf") or not 0 < clip_norm < float("inf"):
        raise ValueError("Coefficient and clip norm must be positive and finite")
    params = list(params)
    if {id(p) for group in optimizer.param_groups for p in group["params"]} != {id(p) for p in params}:
        raise ValueError("Optimizer must contain exactly the predictor parameters")
    if synchronize_timing and params and params[0].device.type == 'cuda':
        torch.cuda.synchronize(params[0].device)
    started = time.perf_counter()
    before = [p.detach().clone() for p in params]
    optimizer.zero_grad(set_to_none=True)
    loss = loss_closure()
    (consistency_coef * loss).backward()
    raw = torch.cat([p.grad.detach().reshape(-1) for p in params])
    raw_norm = float(raw.norm())
    sam_norm = None
    epsilon_norm = 0.
    perturbed_loss = None
    raw_sam_cosine = None
    restoration_status = "NOT_APPLICABLE"
    if strategy == "sam_adam" and sam_radius > 0:
        if not torch.isfinite(raw).all() or raw_norm == 0:
            optimizer.zero_grad(set_to_none=True)
            raise ValueError("SAM needs a finite nonzero gradient")
        epsilon = [sam_radius * p.grad.detach() / raw.norm() for p in params]
        try:
            with torch.no_grad():
                for p, e in zip(params, epsilon):
                    p.add_(e)
            optimizer.zero_grad(set_to_none=True)
            sam_loss = loss_closure()
            perturbed_loss = float(sam_loss.detach())
            (consistency_coef * sam_loss).backward()
            sam_norm = float(torch.sqrt(sum(p.grad.detach().square().sum() for p in params)))
            epsilon_norm = float(torch.sqrt(sum(e.square().sum() for e in epsilon)))
            sam_gradient = torch.cat([p.grad.detach().reshape(-1) for p in params])
            if sam_norm:
                raw_sam_cosine = float(torch.dot(raw, sam_gradient) / (raw.norm() * sam_gradient.norm()))
        finally:
            with torch.no_grad():
                for p, original in zip(params, before):
                    p.copy_(original)
        if not all(torch.equal(p.detach(), q) for p, q in zip(params, before)):
            raise AssertionError("SAM predictor restoration failed")
        restoration_status = "PASS"
    norm = torch.nn.utils.clip_grad_norm_(params, clip_norm, error_if_nonfinite=True)
    clipped_norm = float(torch.sqrt(sum(p.grad.detach().square().sum() for p in params)))
    optimizer.step()
    if synchronize_timing and params and params[0].device.type == 'cuda':
        torch.cuda.synchronize(params[0].device)
    delta = torch.cat([(p.detach() - q).reshape(-1) for p, q in zip(params, before)])
    # Keep the historical adapter's reduction order for its update metric.
    delta_norm = float(torch.sqrt(sum((p.detach()-q).square().sum() for p, q in zip(params, before))))
    cosine = float(torch.dot(raw, delta) / (raw.norm() * delta.norm())) if raw_norm and delta_norm else None
    steps = [int(state["step"]) for state in optimizer.state.values() if "step" in state]
    parameter_norm = float(torch.sqrt(sum(p.detach().square().sum() for p in params)))
    return PredictorUpdateTrace(float(loss.detach()), float(norm), delta_norm, raw_norm,
                                clipped_norm, sam_norm, epsilon_norm, cosine,
                                time.perf_counter() - started, max(steps, default=0),
                                delta.detach().clone() if capture_displacement else None,
                                perturbed_loss, raw_sam_cosine, parameter_norm,
                                restoration_status)

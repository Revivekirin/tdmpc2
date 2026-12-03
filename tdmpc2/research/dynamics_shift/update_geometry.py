"""Controlled, predictor-only one-step Adam and Euclidean SAM+Adam."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import torch

from .gradient_curvature import ParameterLayout
from .objectives import one_step_dynamics_mse


@dataclass
class UpdateTrace:
    method: str
    loss: float
    gradient: torch.Tensor
    clipped_gradient: torch.Tensor
    sam_gradient: torch.Tensor | None
    epsilon: torch.Tensor
    displacement: torch.Tensor
    parameters_before: torch.Tensor
    parameters_after: torch.Tensor
    optimizer_before: dict
    optimizer_after: dict
    preclip_norm: float
    sam_preclip_norm: float | None


def encoded_batch(model, observations, actions, successors):
    reference = next(model._dynamics.parameters())
    obs = torch.as_tensor(observations, dtype=reference.dtype, device=reference.device)
    act = torch.as_tensor(actions, dtype=reference.dtype, device=reference.device)
    nxt = torch.as_tensor(successors, dtype=reference.dtype, device=reference.device)
    with torch.no_grad():
        z = model.encode(obs, None).detach()
        target = model.encode(nxt, None).detach()
    return z, act, target


def predictor_loss(model, batch):
    return one_step_dynamics_mse(model, *batch)


def prepare_predictor(model):
    model.requires_grad_(False)
    model._dynamics.requires_grad_(True)
    model.eval()
    return ParameterLayout.from_model(model)


def fresh_adam(model, *, lr, betas=(.9, .999), eps=1e-8, weight_decay=0.):
    if weight_decay != 0.:
        raise ValueError("Controlled predictor experiment requires zero weight decay")
    return torch.optim.Adam(model._dynamics.parameters(), lr=lr, betas=betas, eps=eps,
                            weight_decay=weight_decay)


def one_step(model, batch, optimizer, *, method="adam", clip_norm=10.,
             consistency_coef=1., sam_radius=None):
    if method not in ("adam", "sam") or clip_norm <= 0 or consistency_coef <= 0:
        raise ValueError("Invalid one-step settings")
    if method == "sam" and (sam_radius is None or sam_radius <= 0):
        raise ValueError("SAM requires an explicit positive radius")
    layout = ParameterLayout.from_model(model)
    params = layout.parameters(model)
    if any(not p.requires_grad for p in params):
        raise ValueError("Predictor is not trainable")
    if {id(p) for group in optimizer.param_groups for p in group["params"]} != {id(p) for p in params}:
        raise ValueError("Optimizer must contain exactly predictor parameters")
    before = layout.flatten(tuple(p.detach().clone() for p in params))
    state_before = deepcopy(optimizer.state_dict())
    optimizer.zero_grad(set_to_none=True)
    loss = consistency_coef * predictor_loss(model, batch)
    loss.backward()
    grad = layout.flatten(tuple(p.grad.detach().clone() for p in params))
    epsilon = torch.zeros_like(grad)
    sam_gradient = None
    sam_norm = None
    if method == "sam":
        norm = grad.norm()
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError("SAM requires a finite nonzero gradient")
        epsilon = sam_radius * grad / norm
        try:
            with torch.no_grad():
                for p, e in zip(params, layout.unflatten(epsilon)):
                    p.add_(e)
            optimizer.zero_grad(set_to_none=True)
            (consistency_coef * predictor_loss(model, batch)).backward()
            sam_gradient = layout.flatten(tuple(p.grad.detach().clone() for p in params))
            sam_norm = float(sam_gradient.norm())
        finally:
            with torch.no_grad():
                for p, original in zip(params, layout.unflatten(before)):
                    p.copy_(original)
        if not torch.equal(layout.flatten(tuple(p.detach() for p in params)), before):
            raise AssertionError("SAM perturbation restoration failed")
    preclip = torch.nn.utils.clip_grad_norm_(params, clip_norm, error_if_nonfinite=True)
    clipped = layout.flatten(tuple(p.grad.detach().clone() for p in params))
    optimizer.step()
    after = layout.flatten(tuple(p.detach().clone() for p in params))
    state_after = deepcopy(optimizer.state_dict())
    steps = [v["step"] for v in optimizer.state.values()]
    if len(steps) != len(params) or any(int(x) != 1 for x in steps):
        raise AssertionError("Expected exactly one base Adam step")
    optimizer.zero_grad(set_to_none=True)
    return UpdateTrace(method, float(loss.detach()), grad.detach(), clipped.detach(),
                       sam_gradient.detach() if sam_gradient is not None else None,
                       epsilon.detach(), (after-before).detach(), before.detach(), after.detach(),
                       state_before, state_after, float(preclip), sam_norm)

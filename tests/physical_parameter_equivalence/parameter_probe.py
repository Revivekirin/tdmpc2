"""Matrix-free virtual dynamics perturbations; checkpoints are never edited."""

from __future__ import annotations

import math


def _flat(values):
    import torch
    return torch.cat([value.reshape(-1) for value in values])


def make_response(agent, observations, actions):
    """Return f(theta+u)(z,a), with theta held fixed through functional_call."""
    import torch

    model = agent.model
    if model.cfg.multitask:
        raise NotImplementedError("This probe supports the single-task HalfCheetah model")
    with torch.no_grad():
        z = model.encode(torch.as_tensor(observations, device=agent.device,
                                         dtype=torch.float32), None).detach()
    a = torch.as_tensor(actions, device=agent.device, dtype=torch.float32)
    inputs = torch.cat((z, a), dim=-1)
    module = model._dynamics
    named = list(module.named_parameters())
    fixed = {name: p.detach().clone() for name, p in named}
    buffers = {name: b.detach().clone() for name, b in module.named_buffers()}
    sizes = [p.numel() for _, p in named]
    total = sum(sizes)
    zero = torch.zeros(total, device=agent.device, dtype=inputs.dtype)

    def response(u):
        if u.numel() != total:
            raise ValueError("Dynamics perturbation has incorrect size")
        offsets = u.split(sizes)
        mapping = {name: fixed[name] + delta.reshape_as(fixed[name])
                   for (name, _), delta in zip(named, offsets)}
        mapping.update(buffers)
        return torch.func.functional_call(module, mapping, (inputs,))

    return response, zero


def _project(vector, radius):
    import torch
    norm = torch.linalg.vector_norm(vector)
    return vector * min(1.0, radius / max(float(norm), 1e-30))


def _adam_step(vector, gradient, first, second, iteration, lr, *, maximize=False):
    import torch
    first = 0.9 * first + 0.1 * gradient
    second = 0.999 * second + 0.001 * gradient.square()
    direction = (first / (1 - 0.9 ** iteration)) / ((second / (1 - 0.999 ** iteration)).sqrt() + 1e-8)
    return vector + lr * direction if maximize else vector - lr * direction, first, second


def optimize_linear(response, zero, b_fit, *, radius, iterations, lr):
    """Projected matrix-free least squares using JVP and VJP at theta."""
    import torch
    _, jvp = torch.func.linearize(response, zero)
    _, vjp = torch.func.vjp(response, zero)
    u = zero.clone()
    first = torch.zeros_like(u)
    second = torch.zeros_like(u)
    history = []
    for iteration in range(1, iterations + 1):
        residual = jvp(u) + b_fit
        grad = (2.0 / residual.numel()) * vjp(residual)[0]
        proposed, first, second = _adam_step(u, grad, first, second, iteration, lr)
        u = _project(proposed, radius).detach()
        history.append(float(residual.square().mean()))
    return u, jvp(u).detach(), history


def optimize_nonlinear(response, zero, b_fit, *, radius, iterations, lr):
    import torch
    with torch.no_grad():
        base = response(zero).detach()
    u = torch.nn.Parameter(zero.clone())
    optimizer = torch.optim.Adam([u], lr=lr)
    history = []
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        residual = response(u) - base + b_fit
        loss = residual.square().mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            u.copy_(_project(u, radius))
        history.append(float(loss.detach()))
    return u.detach().clone(), history


def maximize_loss(response, zero, target, *, radius, iterations, lr):
    """Projected ascent on base-condition prediction loss, a diagnostic direction."""
    import torch
    u = torch.nn.Parameter(zero.clone())
    optimizer = torch.optim.Adam([u], lr=lr)
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        loss = (response(u) - target).square().mean()
        (-loss).backward()
        optimizer.step()
        with torch.no_grad():
            u.copy_(_project(u, radius))
    return u.detach().clone()


def random_u(zero, radius, seed):
    import torch
    generator = torch.Generator(device=zero.device).manual_seed(seed)
    direction = torch.randn(zero.shape, generator=generator, device=zero.device, dtype=zero.dtype)
    return radius * direction / direction.norm()


def metrics(response_fit, response_test, zero, u, b_fit, b_test):
    import torch
    with torch.no_grad():
        af = response_fit(u) - response_fit(zero)
        at = response_test(u) - response_test(zero)
        fit_residual = torch.sqrt((af + b_fit).square().mean())
        test_residual = torch.sqrt((at + b_test).square().mean())
        fit_b = torch.sqrt(b_fit.square().mean())
        test_b = torch.sqrt(b_test.square().mean())
        dot = (at * -b_test).mean()
        anorm = torch.sqrt(at.square().mean())
        cosine = (dot / (anorm * test_b)).item() if float(anorm * test_b) > 1e-12 else None
        return dict(parameter_norm=float(u.norm()), parameter_response_norm=float(anorm),
                    physical_fit_norm=float(fit_b), physical_test_norm=float(test_b),
                    fit_residual=float(fit_residual), heldout_residual=float(test_residual),
                    fit_coverage=(1 - float(fit_residual / fit_b) ** 2) if float(fit_b) > 1e-12 else None,
                    heldout_coverage=(1 - float(test_residual / test_b) ** 2) if float(test_b) > 1e-12 else None,
                    heldout_alignment_cosine=cosine)


def heldout_sharpness(response, zero, target, u, *, radius, directions, seed):
    """Finite candidate search; values are not certified suprema."""
    import torch
    base = float((response(zero) - target).square().mean().detach())
    candidates = [zero, u]
    candidates += [random_u(zero, radius, seed + i) for i in range(directions)]
    s0, s1 = 0.0, 0.0
    for candidate in candidates:
        trial = candidate.detach().clone().requires_grad_(True)
        loss = (response(trial) - target).square().mean()
        grad, = torch.autograd.grad(loss, trial)
        s0 = max(s0, float(loss.detach()) - base)
        s1 = max(s1, float(grad.square().sum()))
    return dict(base_loss=base, s0_estimate=s0, s1_estimate=s1,
                candidate_count=len(candidates))

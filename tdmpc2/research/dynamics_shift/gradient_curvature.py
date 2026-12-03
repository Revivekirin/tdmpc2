"""Predictor-only Euclidean and fixed layer-scaled differential geometry."""
from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class ParameterLayout:
    names: tuple[str, ...]
    shapes: tuple[torch.Size, ...]
    sizes: tuple[int, ...]

    @classmethod
    def from_model(cls, model):
        entries = list(model._dynamics.named_parameters())
        return cls(tuple(n for n, _ in entries), tuple(p.shape for _, p in entries),
                   tuple(p.numel() for _, p in entries))

    @property
    def size(self):
        return sum(self.sizes)

    def parameters(self, model):
        entries = list(model._dynamics.named_parameters())
        if tuple(n for n, _ in entries) != self.names or tuple(p.shape for _, p in entries) != self.shapes:
            raise ValueError("Predictor parameter layout changed")
        return tuple(p for _, p in entries)

    def flatten(self, tensors):
        if len(tensors) != len(self.sizes) or any(t.shape != s for t, s in zip(tensors, self.shapes)):
            raise ValueError("Tensor layout differs")
        return torch.cat([t.reshape(-1) for t in tensors])

    def unflatten(self, vector):
        if vector.ndim != 1 or vector.numel() != self.size:
            raise ValueError("Vector length differs")
        return tuple(x.reshape(shape) for x, shape in zip(vector.split(self.sizes), self.shapes))

    def scale_vector(self, vector, scales, *, inverse=False):
        if len(scales) != len(self.sizes):
            raise ValueError("Scale layout differs")
        factors = [float(s) * len(scales) ** .5 for s in scales]
        pieces = self.unflatten(vector)
        return self.flatten(tuple(x / f if inverse else x * f for x, f in zip(pieces, factors)))


def gradient(model, loss, layout=None, *, create_graph=False):
    layout = layout or ParameterLayout.from_model(model)
    params = layout.parameters(model)
    value = loss()
    grads = torch.autograd.grad(value, params, create_graph=create_graph)
    return value, layout.flatten(grads)


def hvp(model, loss, vector, layout=None):
    layout = layout or ParameterLayout.from_model(model)
    params = layout.parameters(model)
    value = loss()
    grads = torch.autograd.grad(value, params, create_graph=True)
    dot = sum((g * v).sum() for g, v in zip(grads, layout.unflatten(vector)))
    result = torch.autograd.grad(dot, params)
    return layout.flatten(result).detach()


def lanczos_extremes(operator, dimension, *, k=4, iterations=24, seed=0,
                     dtype=torch.float64, device="cpu", tolerance=1e-4):
    """Full-reorthogonalized Lanczos; return signed extreme Ritz pairs and residuals."""
    if not 1 <= k <= iterations <= dimension:
        raise ValueError("Require 1 <= k <= iterations <= dimension")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(dimension, generator=generator, dtype=dtype).to(device)
    q = q / q.norm()
    basis, diagonal, off_diagonal = [], [], []
    beta = q.new_zeros(())
    previous = torch.zeros_like(q)
    for _ in range(iterations):
        z = operator(q).to(device=device, dtype=dtype)
        if z.shape != q.shape:
            raise ValueError("HVP shape differs")
        alpha = torch.dot(q, z)
        z = z - alpha * q - beta * previous
        for old in basis + [q]:
            z = z - torch.dot(old, z) * old
        for old in basis + [q]:
            z = z - torch.dot(old, z) * old
        basis.append(q)
        diagonal.append(alpha)
        beta = z.norm()
        if len(basis) == iterations or beta <= torch.finfo(dtype).eps * max(1., float(z.norm())):
            break
        off_diagonal.append(beta)
        previous, q = q, z / beta
    tridiagonal = torch.diag(torch.stack(diagonal))
    if off_diagonal:
        b = torch.stack(off_diagonal)
        tridiagonal += torch.diag(b, 1) + torch.diag(b, -1)
    values, coefficients = torch.linalg.eigh(tridiagonal)
    vectors = torch.stack(basis, dim=1) @ coefficients
    choices = list(range(min(k, len(values)))) + list(range(max(k, len(values)-k), len(values)))
    choices = sorted(set(choices))
    results = []
    for index in choices:
        vector = vectors[:, index]
        eigenvalue = values[index]
        residual = (operator(vector).to(device=device, dtype=dtype) - eigenvalue * vector).norm()
        relative = float(residual / max(1., abs(float(eigenvalue))))
        results.append(dict(value=float(eigenvalue), vector=vector.detach(),
                            residual=float(residual), relative_residual=relative,
                            converged=relative <= tolerance))
    return results

"""CPU-only numerical and bank-integrity checks for predictor flatness."""

import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from research.dynamics_shift.flatness import (  # noqa: E402
    PredictorGeometry, maximize_loss, predictor_perturbation,
)
from research.dynamics_shift.flatness_evaluation import (  # noqa: E402
    differentiable_bank_loss, evaluate_flatness, score_bank,
)
from research.dynamics_shift.checkpoints import model_hashes  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._encoder = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        self._dynamics = torch.nn.Linear(2, 1, dtype=torch.float64)
        self._reward = torch.nn.Linear(1, 1, dtype=torch.float64)
        self._Qs = torch.nn.Linear(1, 1, dtype=torch.float64)
        self._target_Qs_params = torch.nn.Linear(1, 1, dtype=torch.float64)
        self._pi = torch.nn.Linear(1, 1, dtype=torch.float64)
        with torch.no_grad():
            self._encoder.weight.fill_(1.0)
            self._dynamics.weight.copy_(torch.tensor([[0.3, 0.2]], dtype=torch.float64))
            self._dynamics.bias.fill_(0.1)

    def encode(self, obs, task):
        return self._encoder(obs)

    def next(self, latent, action, task):
        return self._dynamics(torch.cat((latent, action), -1))


def bank(tmp_path):
    path = tmp_path / "bank.npz"
    np.savez(path, observations=np.array([[0.], [1.], [2.]], dtype=np.float32),
             actions=np.array([[0.], [0.5]], dtype=np.float32))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_zero_radius_restoration_and_nondynamics_invariance():
    model = Tiny()
    geometry = PredictorGeometry.from_model(model)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    direction = geometry.random_direction(model, 12)
    with predictor_perturbation(model, geometry, tuple(0 * x for x in direction), 0):
        assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    with pytest.raises(RuntimeError):
        with predictor_perturbation(model, geometry, tuple(.01 * x for x in direction), .01):
            assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items()
                       if not key.startswith("_dynamics."))
            raise RuntimeError("injected")
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_direction_seed_bounds_and_global_rng():
    model = Tiny()
    geometry = PredictorGeometry.from_model(model)
    global_before = torch.get_rng_state().clone()
    a = geometry.random_direction(model, 7)
    b = geometry.random_direction(model, 7)
    c = geometry.random_direction(model, 8)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert any(not torch.equal(x, y) for x, y in zip(a, c))
    assert torch.equal(torch.get_rng_state(), global_before)
    geometry.verify(tuple(.02 * x for x in a), .02, boundary=True)
    with pytest.raises(ValueError, match="exceeds"):
        geometry.verify(tuple(.03 * x for x in a), .02)


def test_gradient_dual_norm_matches_finite_difference():
    model = Tiny()
    geometry = PredictorGeometry.from_model(model)
    loss = lambda: (model.next(torch.tensor([[1.]], dtype=torch.float64),
                               torch.tensor([[0.5]], dtype=torch.float64), None) - 2).square().mean()
    base, dual = geometry.gradient_norm(model, loss)
    params = geometry.parameters(model)
    for p in params:
        p.requires_grad_(True)
    grads = torch.autograd.grad(loss(), params)
    direction = tuple(len(params) * s * s * g / dual
                      for s, g in zip(geometry.scales, grads))
    epsilon = 1e-5
    with predictor_perturbation(model, geometry, tuple(epsilon * x for x in direction), epsilon):
        plus = float(loss().detach())
    with predictor_perturbation(model, geometry, tuple(-epsilon * x for x in direction), epsilon):
        minus = float(loss().detach())
    assert geometry.distance(direction) == pytest.approx(1)
    assert (plus - minus) / (2 * epsilon) == pytest.approx(dual, rel=1e-5)
    assert base == pytest.approx(float(loss().detach()))


def test_projected_maximum_and_bank_integrity(tmp_path):
    model = Tiny()
    geometry = PredictorGeometry.from_model(model)
    path, sha = bank(tmp_path)
    callback = differentiable_bank_loss(model, path, sha, batch_size=1)
    base = score_bank(model, path, sha, batch_size=1).latent_mse
    assert float(callback().detach()) == pytest.approx(base)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    delta, maximum = maximize_loss(model, geometry, callback, .02, steps=4, starts=2, seed=4)
    geometry.verify(delta, .02)
    assert maximum >= base - 1e-12
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    with pytest.raises(ValueError, match="identity mismatch"):
        score_bank(model, path, "0" * 64)
    with pytest.raises(ValueError, match="identity mismatch"):
        differentiable_bank_loss(model, path, "0" * 64)
    np.savez(path, observations=np.array([[0.], [1.], [2.]], dtype=np.float32),
             actions=np.array([[0.], [0.5]], dtype=np.float32),
             terminated=np.array([True, False]))
    changed = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="boundary"):
        differentiable_bank_loss(model, path, changed)


def test_matched_rows_and_calibration_separation(tmp_path):
    model = Tiny()
    model.requires_grad_(False)
    model.eval()
    calibration, calibration_sha = bank(tmp_path)
    nominal = tmp_path / "nominal.npz"
    shifted = tmp_path / "shifted.npz"
    np.savez(nominal, observations=np.array([[0.], [1.1], [2.2]], dtype=np.float32),
             actions=np.array([[0.], [0.5]], dtype=np.float32))
    np.savez(shifted, observations=np.array([[0.], [1.5], [3.]], dtype=np.float32),
             actions=np.array([[0.], [0.5]], dtype=np.float32))
    nominal_sha = hashlib.sha256(nominal.read_bytes()).hexdigest()
    shifted_sha = hashlib.sha256(shifted.read_bytes()).hexdigest()
    source = tmp_path / "model.pt"
    source.write_bytes(b"mock source identity")
    descriptor = SimpleNamespace(task="nsgym-halfcheetah", path=source,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        nominal_sha256="a" * 64, format="nominal")
    controller = SimpleNamespace(model=model, component_hashes=model_hashes(model))
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match="distinct"):
        evaluate_flatness(controller, descriptor, (nominal, nominal_sha),
                          [("nominal", nominal, nominal_sha)], [.01], directions=1)
    rows = evaluate_flatness(controller, descriptor, (calibration, calibration_sha),
        [("nominal", nominal, nominal_sha), ("shifted", shifted, shifted_sha)],
        [.01], directions=1, starts=1, steps=2, batch_size=1)
    assert len(rows) == 8  # baseline, two random signs, optimized; each on two banks
    assert {row["sign"] for row in rows if row["perturbation_kind"] == "random"} == {-1, 1}
    assert all(row["signed_loss_change"] == pytest.approx(
        row["perturbed_loss"] - row["base_loss"]) for row in rows)
    assert all(row["signed_loss_change"] == 0 for row in rows if row["perturbation_kind"] == "baseline")
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())

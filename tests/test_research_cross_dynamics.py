"""Numerical checks for read-only cross-dynamics and Euclidean geometry."""

import importlib.util
import csv
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/nsgym/scripts"))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


cross = module("research_cross_dynamics_direct", "tdmpc2/research/dynamics_shift/cross_dynamics.py")
flat = module("research_flatness_direct", "tdmpc2/research/dynamics_shift/flatness.py")
grid = module("research_cross_grid_direct", "experiments/nsgym/scripts/run_cross_dynamics_grid.py")
sharp_grid = module("research_sharp_grid_direct", "experiments/nsgym/analysis/cross_dynamics/run_sharpness_grid.py")
sharp_analysis = module("research_sharp_analysis_direct", "experiments/nsgym/analysis/cross_dynamics/analyze_sharpness.py")


def test_final_sharpness_grid_covers_each_matched_checkpoint_and_bank():
    inventory = [dict(method=method, training_parameter=parameter, adaptation_seed=seed)
                 for method in ("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
                 for parameter in ("bthigh_damping", "torso_mass")
                 for seed in (42000001, 42000002, 42000003)]
    cells = sharp_grid.cells(inventory)
    assert len(cells) == 144
    assert len({(r["method"], r["training_parameter"], r["adaptation_seed"], severity, bank)
                for r, severity, bank in cells}) == 144
    assert {severity for _, severity, _ in cells} == {1., 1.5}
    assert {bank for _, _, bank in cells} == {43000001, 43000002, 43000003}


def test_final_sharpness_pairing_uses_same_adaptation_and_bank_seeds():
    index = {}
    for adapt_index, adapt in enumerate(sharp_analysis.ADAPT):
        for bank_index, bank in enumerate(sharp_analysis.BANK_SEEDS):
            base = 10 * adapt_index + bank_index
            for method, delta in (("D-Adam", 0), ("D-SAM", (-1, 2, 5)[adapt_index])):
                index["bthigh_damping", 1.5, method, adapt, bank, .001] = {
                    "finite_radius_loss_increase": base + delta}
    result = sharp_analysis.paired_metric(index, "bthigh_damping", 1.5, .001,
                                          "D-SAM", "D-Adam", "finite_radius_loss_increase")
    assert result["mean_difference"] == pytest.approx(2.)
    assert result["adaptation_seed_differences"] == pytest.approx([-1., 2., 5.])


def test_full_shards_partition_registered_checkpoints():
    entries = [dict(id=index, training_parameter="bthigh_damping",
                    adaptation_seed="42000001") for index in range(24)]
    shards = [grid.select_entries(entries, "full", 24, index) for index in range(24)]
    assert [len(group) for group in shards] == [1] * 24
    assert {row["id"] for group in shards for row in group} == set(range(24))
    with pytest.raises(ValueError):
        grid.select_entries(entries, "pilot", 2, 0)


def test_discounted_return_to_go_and_truncation():
    np.testing.assert_allclose(cross.discounted_return_to_go([1, 2, 3], .5), [2.75, 3.5, 3])
    assert cross.discounted_return_to_go([7], .995)[0] == 7  # no silent bootstrap
    with pytest.raises(ValueError):
        cross.discounted_return_to_go([1, np.nan], .99)


def test_q_error_sign_and_summary():
    result = cross.q_diagnostics([2., 4., 6.], [1., 3., 5.])
    assert result["bias"] == result["mae"] == result["rmse"] == 1.
    assert result["correlation"] == pytest.approx(1.)


def test_nested_pairing_preserves_effect():
    adam = np.arange(15, dtype=float).reshape(3, 5)
    sam = adam + np.array([[-1.], [2.], [5.]])
    result = cross.paired_cluster_interval(sam, adam, bootstrap=2000)
    assert result["mean_difference"] == pytest.approx(2.)
    assert result["adaptation_seed_differences"] == pytest.approx([-1., 2., 5.])
    assert result["ci95_low"] < 2 < result["ci95_high"]


def test_raw_geometry_matches_flat_l2_and_restores():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._dynamics = torch.nn.Sequential(torch.nn.Linear(2, 3, bias=True),
                                                  torch.nn.Linear(3, 1, bias=False)).double()
    model = Model()
    geometry = flat.PredictorGeometry.raw_euclidean(model)
    parts = [torch.full_like(p, .01) for p in geometry.parameters(model)]
    expected = torch.cat([p.flatten() for p in parts]).norm().item()
    assert geometry.distance(parts) == pytest.approx(expected, rel=1e-12)
    before = [p.detach().clone() for p in geometry.parameters(model)]
    with flat.predictor_perturbation(model, geometry, parts, expected):
        assert any(not torch.equal(p, q) for p, q in zip(geometry.parameters(model), before))
    assert all(torch.equal(p, q) for p, q in zip(geometry.parameters(model), before))


def test_float32_applied_perturbation_stays_inside_radius_and_restores():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._dynamics = torch.nn.Linear(1000, 1, bias=False)

    model = Model()
    geometry = flat.PredictorGeometry.raw_euclidean(model)
    parameter = geometry.parameters(model)[0]
    with torch.no_grad():
        parameter.fill_(1000.)
    before = parameter.detach().clone()
    radius = .001
    delta = (torch.full_like(parameter, radius / np.sqrt(parameter.numel())),)
    assert geometry.distance(delta) <= radius + 1e-8
    naive_distance = geometry.distance((before + delta[0] - before,))
    assert naive_distance > radius + 1e-8
    with flat.predictor_perturbation(model, geometry, delta, radius) as applied:
        assert geometry.distance(applied) <= radius
    assert torch.equal(parameter, before)
    optimized, maximum = flat.maximize_loss(model, geometry,
        lambda: parameter.square().mean(), radius, starts=1, steps=2)
    assert np.isfinite(maximum)
    with flat.predictor_perturbation(model, geometry, optimized, radius) as applied:
        assert geometry.distance(applied) <= radius
    assert torch.equal(parameter, before)


def test_raw_geometry_gradient_and_quadratic_inner_maximum():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._dynamics = torch.nn.ModuleDict({"a": torch.nn.Linear(1, 1, bias=False),
                                                   "b": torch.nn.Linear(1, 1, bias=False)}).double()
    model = Model()
    with torch.no_grad():
        for p in model._dynamics.parameters():
            p.zero_()
    geometry = flat.PredictorGeometry.raw_euclidean(model)
    params = geometry.parameters(model)
    def loss():
        return (params[0] - 1).square().sum() + 4 * (params[1] + 1).square().sum()
    base, norm = geometry.gradient_norm(model, loss)
    assert base == pytest.approx(5.)
    assert norm == pytest.approx(np.hypot(2, 8))
    before = [p.detach().clone() for p in params]
    delta, best = flat.maximize_loss(model, geometry, loss, .1, starts=3, steps=12)
    assert geometry.distance(delta) <= .1 + 1e-8
    assert best > base
    assert all(torch.equal(p, q) for p, q in zip(params, before))

    def gradient_square():
        with torch.enable_grad():
            grads = torch.autograd.grad(loss(), params, create_graph=True)
            return sum(g.square().sum() for g in grads)
    direction, maximum = flat.maximize_loss(model, geometry, gradient_square,
                                            .1, starts=3, steps=12)
    assert maximum >= norm ** 2
    assert geometry.distance(direction) <= .1 + 1e-8
    assert all(torch.equal(p, q) for p, q in zip(params, before))


def test_gradient_norm_maximum_with_frozen_predictor_and_no_grad():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._dynamics = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)

    model = Model()
    parameter = model._dynamics.weight
    with torch.no_grad():
        parameter.fill_(2.)
    parameter.requires_grad_(False)
    geometry = flat.PredictorGeometry.raw_euclidean(model)
    before = parameter.detach().clone()

    def gradient_square():
        with torch.enable_grad():
            value = parameter.square().sum()
            gradient = torch.autograd.grad(value, parameter, create_graph=True)[0]
            return gradient.square().sum()

    with torch.no_grad():
        delta, maximum = flat.maximize_loss(model, geometry, gradient_square,
                                            .01, starts=1, steps=2)
    assert maximum >= 16.
    assert geometry.distance(delta) <= .01 + 1e-8
    assert torch.equal(parameter, before)
    assert not parameter.requires_grad


def test_pilot_aggregator_keeps_matched_method_and_seed_cells(tmp_path):
    root = tmp_path / "evaluation"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps(dict(gate_A="PASS", gate_D="PASS")))
    results = tmp_path / "results"
    frozen = results / "physical-severity-750k-v1/frozen"
    frozen.mkdir(parents=True)
    with (frozen / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("parameter", "severity", "seed", "episode_return"))
        writer.writeheader()
        for severity in (1.25, 1.5, 2.):
            for seed in range(43000001, 43000004):
                writer.writerow(dict(parameter="bthigh_damping", severity=severity,
                                     seed=seed, episode_return=10.))
    for method in ("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM"):
        for severity in (1.25, 1.5, 2.):
            directory = root / "cross_dynamics/pilot" / f"{method}-{severity}"
            directory.mkdir(parents=True)
            (directory / "manifest.json").write_text(json.dumps(dict(status="PASS", state_unchanged=True)))
            with (directory / "episodes.csv").open("w", newline="") as stream:
                fields = ("training_parameter", "evaluation_severity", "method", "adaptation_seed",
                    "evaluation_seed", "episode_return", "discounted_return", "mean_velocity",
                    "control_cost", "episode_length", "action_saturation", "q_bias", "q_mae", "q_rmse")
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for seed in range(43000001, 43000004):
                    writer.writerow(dict(training_parameter="bthigh_damping",
                        evaluation_severity=severity, method=method, adaptation_seed=42000001,
                        evaluation_seed=seed, episode_return=12. if method.endswith("SAM") else 11.,
                        discounted_return=8., mean_velocity=1., control_cost=1., episode_length=1000,
                        action_saturation=.1, q_bias=.2, q_mae=.3, q_rmse=.4))
    command = [sys.executable, str(ROOT / "experiments/nsgym/scripts/analyze_cross_dynamics.py"),
               "--phase", "pilot", "--output-root", str(root), "--results", str(results)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    analysis = root / "analysis/pilot"
    with (analysis / "raw_episode_returns.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 36
    with (analysis / "paired_sam_adam.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 6
    assert all(float(row["mean_difference"]) == 1. for row in pairs)
    assert all(row["interval_status"] == "NOT_RUN_one_adaptation_seed" for row in pairs)

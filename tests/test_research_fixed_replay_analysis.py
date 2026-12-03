"""CPU checks for P1-A moment recovery and P1-B sweep guards."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.fixed_replay_trajectory import (ADDITIONAL_RADII,
    development_stop_reason, first_adam_gradient_from_state, load_predictor_snapshot,
    load_reference_trajectory, predictor_vector, vector_cosine)


def test_fresh_adam_moment_recovers_optimizer_gradient():
    model = torch.nn.Linear(3, 2).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(4, 3, dtype=torch.double)
    target = torch.randn(4, 2, dtype=torch.double)
    before = {k:v.detach().clone() for k,v in model.state_dict().items()}
    optimizer.zero_grad(set_to_none=True)
    (model(x)-target).square().mean().backward()
    gradient = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])
    optimizer.step()
    saved = dict(predictor=model.state_dict(), optimizer=optimizer.state_dict())
    recovered = first_adam_gradient_from_state(saved)
    assert torch.allclose(recovered, gradient, rtol=1e-12, atol=1e-12)
    assert predictor_vector(saved).numel() == gradient.numel()
    assert not torch.equal(predictor_vector(saved),
                           torch.cat([v.reshape(-1) for v in before.values()]))


def test_development_stop_rule_and_radius_order():
    assert tuple(sorted(ADDITIONAL_RADII)) == ADDITIONAL_RADII
    assert min(ADDITIONAL_RADII) > .001
    assert development_stop_reason(1.049, 1.049, 1., 1.) is None
    assert development_stop_reason(1.051, 1., 1., 1.) == "shifted_development_h1_degraded"
    assert development_stop_reason(1., 1.051, 1., 1.) == "nominal_development_h1_degraded"
    assert development_stop_reason(float("nan"), 1., 1., 1.) == "nonfinite_or_nonpositive_development_loss"
    assert vector_cosine(torch.ones(3), torch.ones(3)) == 1.


def test_reference_p1_tape_and_first_step_identity_if_available():
    root = Path(__file__).resolve().parents[1] / "results/nsgym/p1-fixed-replay-50-seed42000001-v1"
    if not root.exists():
        pytest.skip("Transferred P1 artifacts are unavailable")
    manifest, tape, updates, milestones = load_reference_trajectory(root)
    assert manifest["status"] == "PASS" and tape.shape == (50, 64)
    start = predictor_vector(load_predictor_snapshot(root, "adam", 0))
    gradient = first_adam_gradient_from_state(load_predictor_snapshot(root, "adam", 1))
    assert gradient.norm() > 0
    for arm in ("sam_1e-05", "sam_0.0001", "sam_0.001"):
        assert torch.equal(start, predictor_vector(load_predictor_snapshot(root, arm, 0)))
        assert not torch.equal(gradient, first_adam_gradient_from_state(load_predictor_snapshot(root, arm, 1)))


def test_sweep_gap_figure_accepts_subset_of_completed_arms(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "experiments/nsgym/scripts/run_fixed_replay_trajectory.py"
    spec = importlib.util.spec_from_file_location("p1_sweep_cli_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [dict(arm="sam_0.01", step=step, adam_parameter_gap=step * .01)
            for step in (0,1,5,10,25,50)]
    module.render_sweep_gap(tmp_path, rows, ("sam_0.01",))
    assert (tmp_path/"adam_parameter_gap.png").stat().st_size > 1000

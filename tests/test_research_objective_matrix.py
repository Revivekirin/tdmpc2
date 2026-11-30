"""Task contracts resolve all four objective cells without exchanging budgets."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
sys.path.insert(0, str(ROOT / "experiments/nsgym/scripts"))
from research.dynamics_shift.matrix import OBJECTIVE_CELLS, resolve_objective_matrix


@pytest.mark.parametrize("task", ["halfcheetah", "reacher"])
def test_resolved_task_matrix_preserves_historical_task_contract(task):
    if task == "halfcheetah":
        import run_dynamics_q as runner
        base, _ = runner.configuration()
        expected = (1000, 3000, 12, 42000001, 43000001)
    else:
        import run_reacher_dynamics_q as runner
        base, _ = runner.contract()
        expected = (50, 10000, 24, 53000001, 54000001)
    original = deepcopy(base)
    cells = resolve_objective_matrix(base, rollout_horizon=3,
                                     temporal_discount=.5, normalization_mode="horizon")
    assert base == original and cells["A"] == original
    assert set(cells) == set(OBJECTIVE_CELLS)
    for cell, config in cells.items():
        assert (config["horizon"], config["transitions"], len(config["conditions"]),
                config["adaptation_seeds"][0], config["evaluation_seeds"][0]) == expected
        assert all(config[key] == base[key] for key in base if key != "q_gradient_input")
        assert config["q_gradient_input"] == ("detached_imagined_latent_per_position"
            if cell in ("B", "D") else base["q_gradient_input"])
        assert (config.get("dynamics_objective", "one_step_dynamics_consistency"),
                config.get("critic_objective", "replay_encoded_critic")) == OBJECTIVE_CELLS[cell]
        if cell != "A":
            assert (config["rollout_horizon"], config["temporal_discount"],
                    config["normalization_mode"]) == (3, .5, "horizon")


def test_matrix_rejects_cross_task_or_overlong_rollout():
    with pytest.raises(ValueError, match="Only HalfCheetah"):
        resolve_objective_matrix({"task": "hopper", "horizon": 100},
                                 rollout_horizon=3, temporal_discount=.5,
                                 normalization_mode="horizon")
    with pytest.raises(ValueError, match="episode horizon"):
        resolve_objective_matrix({"task": "reacher", "horizon": 2},
                                 rollout_horizon=3, temporal_discount=.5,
                                 normalization_mode="horizon")


@pytest.mark.parametrize("task", ["halfcheetah", "reacher"])
def test_study_wrapper_binds_objectives_and_source_hashes(task):
    config = ROOT / f"experiments/nsgym/configs/objective_matrix/{task}-D.json"
    if task == "halfcheetah":
        import run_halfcheetah_objective_matrix as wrapper
        resolved, _ = wrapper.configuration(config)
    else:
        import run_reacher_objective_matrix as wrapper
        resolved, _ = wrapper.contract(config)
    assert resolved["critic_objective"] == "imagined_multi_position_critic"
    assert resolved["dynamics_objective"] == "multi_step_imagined_dynamics_consistency"
    assert resolved["q_gradient_input"] == "detached_imagined_latent_per_position"
    assert len(resolved["research_source_hashes"]) == 3


def test_halfcheetah_pilot_audit_selects_one_complete_stream():
    import run_halfcheetah_objective_matrix as wrapper
    import run_dynamics_q as historical
    config, _ = wrapper.configuration(
        ROOT / "experiments/nsgym/configs/objective_matrix/halfcheetah-D.json")
    identities = historical.identities(config)
    selected = wrapper.select_audit_identity(identities, "torso_mass", 2., 42000001)
    assert len(selected) == 1
    assert selected[0]["parameter"] == "torso_mass"
    with pytest.raises(ValueError, match="exactly one"):
        wrapper.select_audit_identity(identities, "torso_mass", 3., 42000001)

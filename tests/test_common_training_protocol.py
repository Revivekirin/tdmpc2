"""Opt-in instrumentation preserves update and RNG state."""

from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import time

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
sys.path.insert(0, str(ROOT / "experiments/nsgym/scripts"))

from research.dynamics_shift.audit import equal_state
from research.dynamics_shift.dynamics import DynamicsAdaptation
from research.dynamics_shift.training_protocol import TrainingProtocol, model_snapshot, normalize_update_record
from test_research_online_predictor_strategy import prepared


def test_protocol_cadence_and_budget_filter():
    protocol = TrainingProtocol.load(ROOT / 'experiments/nsgym/configs/common_training_protocol_v1.json')
    assert [n for n in range(1, 130) if protocol.update_snapshot_due(n)] == \
        list(range(5, 119, 5))
    assert protocol.update_snapshot_due(143)
    assert not protocol.update_snapshot_due(119)
    assert [n for n in protocol.environment_milestones
            if protocol.environment_snapshot_due(n, 3000)] == [0, 300, 750, 1500, 2250, 3000]
    with pytest.raises(ValueError):
        TrainingProtocol(dict(version=2))


def test_d_only_cli_loads_protocol_before_cuda_dependencies(monkeypatch, tmp_path):
    import run_dynamics_only_ttt as runner
    from research.dynamics_shift import training_protocol

    called = []
    monkeypatch.setattr(training_protocol, 'require_clean_revision', lambda root: 'revision')
    monkeypatch.setattr(runner, 'dependencies', lambda: called.append('dependencies'))
    monkeypatch.setattr(runner, 'run_experiment', lambda args, config: called.append('run'))
    monkeypatch.setattr(sys, 'argv', [str(runner.__file__), 'run', '--output',
                                    str(tmp_path/'not-created'), '--training-protocol',
                                    str(ROOT/'experiments/nsgym/configs/common_training_protocol_v1.json')])
    runner.main()
    assert called == ['dependencies', 'run']


def test_d_only_source_hashes_accept_relative_config(monkeypatch):
    import run_dynamics_only_ttt as runner

    monkeypatch.setattr(runner, 'SeverityHalfCheetah', runner.tiny_agent, raising=False)
    config = Path('experiments/nsgym/configs/dynamics_only_ttt.json')
    relative = runner.source_hashes(type('Args', (), dict(config=config))())
    absolute = runner.source_hashes(type('Args', (), dict(config=ROOT/config))())
    assert relative == absolute
    assert str(config) in relative


@pytest.mark.parametrize('strategy,radius', [('adam', 0.), ('sam_adam', .03)])
def test_dq_update_record_does_not_change_model_optimizer_or_rng(strategy, radius):
    plain_agent, plain = prepared(strategy, radius)
    recorded_agent, recorded = prepared(strategy, radius)
    traces = []
    recorded.update_hook = lambda record: traces.append(normalize_update_record(record))
    recorded.diagnostic_interval = 1
    torch_before = torch.random.get_rng_state().clone()
    python_before = random.getstate()
    plain.update()
    plain_rng = torch.random.get_rng_state().clone(), random.getstate()
    torch.random.set_rng_state(torch_before)
    random.setstate(python_before)
    recorded.update()
    assert torch.equal(torch.random.get_rng_state(), plain_rng[0])
    assert random.getstate() == plain_rng[1]
    assert equal_state(plain_agent.model.state_dict(), recorded_agent.model.state_dict())
    assert equal_state(plain.dynamics_optimizer.state_dict(), recorded.dynamics_optimizer.state_dict())
    assert equal_state(plain.q_optimizer.state_dict(), recorded.q_optimizer.state_dict())
    assert equal_state(plain.fixed_state(), recorded.fixed_state())
    assert len(traces) == 1
    assert traces[0]['valid_real_transitions'] == 4
    assert traces[0]['dynamics_optimizer_step'] == traces[0]['q_optimizer_step'] == 1
    assert traces[0]['sam_restoration_status'] == ('PASS' if radius else 'NOT_APPLICABLE')
    assert traces[0]['diagnostic']['fixed_probe_dynamics_loss_after'] >= 0


def test_lightweight_snapshot_keeps_rng_and_is_smaller_than_full(tmp_path):
    agent, adapter = prepared()
    protocol = TrainingProtocol.load(ROOT / 'experiments/nsgym/configs/common_training_protocol_v1.json')
    rng = torch.random.get_rng_state().clone()
    path = tmp_path / 'lightweight.pt'
    started = time.perf_counter()
    size = model_snapshot(path, model=agent.model, identity=dict(method='fixture'),
                          environment_step=75, dynamics_step=1, q_step=0,
                          parent_sha256='fixture', protocol=protocol)
    elapsed = time.perf_counter() - started
    assert elapsed >= 0 and size == path.stat().st_size
    assert torch.equal(torch.random.get_rng_state(), rng)
    payload = torch.load(path, weights_only=True)
    assert equal_state(payload['model'], agent.model.state_dict())
    assert payload['resume'].startswith('evaluation_only')
    full = tmp_path / 'full.pt'
    torch.save(dict(model=agent.model.state_dict(), adapter=adapter.state_dict()), full)
    assert size < full.stat().st_size


def test_dynamics_only_diagnostic_preserves_update_and_rng():
    import run_dynamics_only_ttt as runner

    config = runner.configuration(type('Args', (), dict(config=runner.DEFAULT, command='run'))())
    settings = runner.settings(config, 'decision', 42000001)
    source_agent, _ = prepared(count=0)
    source = source_agent.model
    plain_model, recorded_model = deepcopy(source), deepcopy(source)
    plain = DynamicsAdaptation(plain_model, settings, 1., 10., seed=42000001)
    recorded = DynamicsAdaptation(recorded_model, settings, 1., 10., seed=42000001)
    generator = torch.Generator().manual_seed(834)
    for _ in range(64):
        row = (torch.randn(2, generator=generator),
               torch.randn(1, generator=generator),
               torch.randn(2, generator=generator))
        plain.replay.append(row)
        recorded.replay.append(row)
    traces = []
    recorded.update_hook = lambda record: traces.append(normalize_update_record(record))
    recorded.diagnostic_interval = 1
    rng = torch.random.get_rng_state().clone()
    plain._optimizer_steps(1)
    after_plain = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(rng)
    recorded._optimizer_steps(1)
    assert torch.equal(torch.random.get_rng_state(), after_plain)
    assert equal_state(plain_model.state_dict(), recorded_model.state_dict())
    assert equal_state(plain.optimizer.state_dict(), recorded.optimizer.state_dict())
    assert len(traces) == 1
    assert traces[0]['diagnostic']['fixed_probe_dynamics_loss_after'] >= 0


@pytest.mark.parametrize('dynamics_objective,critic_objective', [
    ('one_step_dynamics_consistency', 'replay_encoded_critic'),
    ('one_step_dynamics_consistency', 'imagined_multi_position_critic'),
    ('multi_step_imagined_dynamics_consistency', 'replay_encoded_critic'),
    ('multi_step_imagined_dynamics_consistency', 'imagined_multi_position_critic'),
])
def test_objective_matrix_instrumentation_preserves_update_and_rng(
        dynamics_objective, critic_objective):
    from research.dynamics_shift.dynamics_critic import DynamicsCriticAdaptation
    from test_research_online_predictor_strategy import CONFIG, IDENTITY

    config = dict(CONFIG, update_every=75, dynamics_objective=dynamics_objective,
                  critic_objective=critic_objective, rollout_horizon=3,
                  temporal_discount=.9, normalization_mode='horizon')
    if dynamics_objective == 'one_step_dynamics_consistency' and \
            critic_objective == 'replay_encoded_critic':
        config['rollout_horizon'] = 1
    rows = []
    generator = torch.Generator().manual_seed(213)
    observation = torch.randn(2, generator=generator)
    for step in range(75):
        successor = torch.randn(2, generator=generator)
        rows.append(dict(observation=observation, action=torch.randn(1, generator=generator),
                         next_observation=successor, reward=.1, discount=.9,
                         terminated=False, truncated=False, episode=0,
                         episode_step=step, global_step=step+1))
        observation = successor
    first_agent, _ = prepared(count=0)
    second_agent, _ = prepared(count=0)
    plain = DynamicsCriticAdaptation(first_agent, config, IDENTITY)
    recorded = DynamicsCriticAdaptation(second_agent, config, IDENTITY)
    for adapter in (plain, recorded):
        adapter.replay.extend(rows)
        adapter.transitions = 75
    traces = []
    recorded.update_hook = lambda record: traces.append(normalize_update_record(record))
    recorded.diagnostic_interval = 1
    rng = torch.random.get_rng_state().clone()
    plain.update()
    after_plain = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(rng)
    recorded.update()
    assert torch.equal(torch.random.get_rng_state(), after_plain)
    assert equal_state(first_agent.model.state_dict(), second_agent.model.state_dict())
    assert equal_state(plain.dynamics_optimizer.state_dict(), recorded.dynamics_optimizer.state_dict())
    assert equal_state(plain.q_optimizer.state_dict(), recorded.q_optimizer.state_dict())
    assert len(traces) == 1
    expected_positions = 3 if critic_objective == 'imagined_multi_position_critic' else 1
    assert len(traces[0]['q_position_losses']) == expected_positions
    expected_horizons = 3 if dynamics_objective.startswith('multi_step') else 1
    assert len(traces[0]['dynamics_horizon_losses']) == expected_horizons

"""Fixed-bank monitoring reuses encoder latents and leaves training untouched."""

import hashlib
import csv
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tdmpc2'))
from research.dynamics_shift.training_prediction import TrainingPredictionMonitor
from research.dynamics_shift.prediction_metrics import latent_horizon_mse
from research.dynamics_shift.audit import equal_state


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2)
        self.dynamics = torch.nn.Linear(3, 2)
        self.encode_calls = 0

    def encode(self, observations, task):
        assert not torch.is_grad_enabled()
        self.encode_calls += 1
        return self.encoder(observations)

    def next(self, latent, action, task):
        assert not torch.is_grad_enabled()
        return self.dynamics(torch.cat((latent, action), -1))


def bank(directory, condition, seed):
    directory.mkdir()
    observations = np.arange(16, dtype=np.float32).reshape(8, 2) * .01
    actions = np.ones((7, 1), dtype=np.float32) * .1
    source = directory/'trajectory.npz'
    np.savez(source, observations=observations, actions=actions)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (directory/'dataset_index.json').write_text(json.dumps([dict(
        file=source.name, sha256=digest, seed=seed, condition=condition)]))
    (directory/'manifest.json').write_text(json.dumps(dict(expected_checkpoint_sha256='nominal-sha')))
    (directory/'completion.json').write_text('{"status":"PASS"}')


def monitor(tmp_path, model):
    nominal, shifted = tmp_path/'nominal', tmp_path/'shifted'
    bank(nominal, dict(parameter='torso_mass', severity=1., schedule='nominal'), 41000001)
    bank(shifted, dict(parameter='torso_mass', severity=1.5, schedule='fixed'), 43000001)
    return TrainingPredictionMonitor(model, nominal_bank=nominal, shifted_bank=shifted,
        parameter='torso_mass', severity=1.5, adaptation_seed=42000001,
        method='DH', optimizer='sam_adam', nominal_sha256='nominal-sha',
        dynamics_horizon=3, settings=dict(version=1, update_interval=5,
            monitor_trajectories_per_condition=1, start_stride=1,
            max_starts_per_trajectory=3, horizons=[1, 3, 'dynamics_horizon']))


def test_cached_monitor_is_read_only_and_matches_existing_prediction_metric(tmp_path):
    torch.manual_seed(23)
    model = Model()
    model.train(True)
    model.encoder.eval()
    optimizer = torch.optim.Adam(model.dynamics.parameters(), lr=.001)
    optimizer.zero_grad(set_to_none=True)
    model.dynamics(torch.ones(1, 3)).square().sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    replay = [torch.ones(2)]
    rng_before = torch.random.get_rng_state().clone()
    observed = monitor(tmp_path, model)
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert model.encode_calls == 2
    model_before = {key: value.clone() for key, value in model.state_dict().items()}
    optimizer_before = deepcopy(optimizer.state_dict())
    replay_before = [row.clone() for row in replay]
    first = observed.evaluate(environment_step=300, optimizer_step=5,
                              q_optimizer_step=0, trigger='optimizer_interval')
    second = observed.evaluate(environment_step=300, optimizer_step=5,
                               q_optimizer_step=0, trigger='optimizer_interval')
    assert first == second and len(first) == 4
    assert {row['horizon'] for row in first} == {1, 3}
    assert {row['bank_label'] for row in first} == {'nominal', 'shifted'}
    assert model.encode_calls == 2
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in model_before.items())
    assert equal_state(optimizer.state_dict(), optimizer_before)
    assert all(torch.equal(a, b) for a, b in zip(replay, replay_before))
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert model.training and model.dynamics.training and not model.encoder.training
    with torch.no_grad():
        trajectory = observed.banks[0]
        original = latent_horizon_mse(model, trajectory['observations'],
            trajectory['actions'], trajectory['starts'], observed.horizons)
    for horizon in observed.horizons:
        expected = sum(row['latent_mse'] for row in original if row['horizon'] == horizon)/3
        actual = next(row['mean_latent_mse'] for row in first
                      if row['bank_label'] == 'nominal' and row['horizon'] == horizon)
        assert actual == pytest.approx(expected, abs=1e-8)
    sys.path.insert(0, str(ROOT/'scripts'))
    import plot_nsgym_training_prediction
    source = tmp_path/'training_prediction.csv'
    with source.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first[0]))
        writer.writeheader()
        writer.writerows(first)
    figures = tmp_path/'figures'
    old_argv = sys.argv
    try:
        sys.argv = ['plot_nsgym_training_prediction.py', '--input', str(source),
                    '--output-dir', str(figures)]
        plot_nsgym_training_prediction.main()
    finally:
        sys.argv = old_argv
    assert list(figures.glob('training-prediction-environment-*.svg'))
    assert list(figures.glob('training-prediction-optimizer-*.svg'))


@pytest.mark.parametrize('strategy,radius', [('adam', 0.), ('sam_adam', .01)])
def test_adaptation_update_with_monitor_matches_unmonitored_update(tmp_path, strategy, radius):
    sys.path.insert(0, str(ROOT/'tests'))
    from test_eight_method_adaptation import SmallAgent, config, records
    from research.dynamics_shift.dynamics_critic import DynamicsCriticAdaptation

    identity = dict(parameter='torso_mass', severity=1.5, adaptation_seed=42000001,
                    method='dh', schedule='fixed')
    torch.manual_seed(43)
    plain_agent = SmallAgent()
    monitored_agent = SmallAgent()
    monitored_agent.model.load_state_dict(plain_agent.model.state_dict())
    settings = config('dh')
    plain = DynamicsCriticAdaptation(plain_agent, settings, identity,
                                    update_strategy=strategy, sam_radius=radius)
    recorded = DynamicsCriticAdaptation(monitored_agent, settings, identity,
                                       update_strategy=strategy, sam_radius=radius)
    watcher = monitor(tmp_path, monitored_agent.model)
    traces = []
    recorded.update_hook = lambda row: (traces.extend(watcher.evaluate(
        environment_step=recorded.transitions, optimizer_step=recorded.dynamics_steps,
        q_optimizer_step=recorded.q_steps, trigger='optimizer_interval')))

    def train(adapter):
        for step, row in enumerate(records()):
            adapter.observe(row['observation'], row['action'], row['next_observation'],
                            row['reward'], False, row['truncated'], 0, step, 9., 6.)

    rng = torch.random.get_rng_state().clone()
    train(plain)
    expected_rng = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(rng)
    train(recorded)
    assert traces and torch.equal(torch.random.get_rng_state(), expected_rng)
    assert equal_state(plain_agent.model.state_dict(), monitored_agent.model.state_dict())
    assert equal_state(plain.dynamics_optimizer.state_dict(),
                       recorded.dynamics_optimizer.state_dict())
    assert equal_state(plain.q_optimizer.state_dict(), recorded.q_optimizer.state_dict())
    assert equal_state(plain.state_dict()['replay'], recorded.state_dict()['replay'])

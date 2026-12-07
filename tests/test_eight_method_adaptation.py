"""Eight-method objective contracts, frozen modules, SAM, and update counts."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tdmpc2'))
sys.path.insert(0, str(ROOT/'experiments/nsgym/scripts'))

import run_dynamics_q as runner
from research.dynamics_shift.audit import equal_state
from research.dynamics_shift.dynamics_critic import DynamicsCriticAdaptation


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._encoder = torch.nn.Linear(2, 2)
        self._dynamics = torch.nn.Linear(3, 2)
        self._Qs = torch.nn.ModuleList([torch.nn.Linear(3, 3) for _ in range(2)])
        self._detach_Qs_params = self._Qs
        self._target_Qs_params = deepcopy(self._Qs)
        self._reward = torch.nn.Linear(3, 1)
        self._pi = torch.nn.Linear(2, 1)

    def encode(self, observation, task):
        return self._encoder(observation)

    def next(self, latent, action, task):
        return self._dynamics(torch.cat((latent, action), -1))

    def Q(self, latent, action, task, return_type):
        features = torch.cat((latent, action), -1)
        return torch.stack([head(features) for head in self._Qs])

    def soft_update_target_Q(self):
        for target, online in zip(self._target_Qs_params.parameters(), self._Qs.parameters()):
            target.lerp_(online, .01)


class SmallAgent:
    def __init__(self):
        self.model = SmallModel()
        self.discount = .995
        self.cfg = SimpleNamespace(num_bins=3, num_q=2, vmin=-1., vmax=1.,
                                   bin_size=1., tau=.01)

    def _td_target(self, next_z, reward, terminal, task):
        return reward


def config(method):
    path = ROOT/'experiments/nsgym/configs/eight_methods'/f'{method}.json'
    settings, _ = runner.configuration(path)
    return dict(settings, horizon=4, batch_size=2, warmup=2, update_every=1)


def records():
    rows = []
    for step in range(4):
        rows.append(dict(observation=torch.tensor([.1+step*.01, -.2]),
                         action=torch.tensor([.2]),
                         next_observation=torch.tensor([.11+step*.01, -.2]),
                         reward=.1, discount=.995, terminated=False,
                         truncated=step==3, episode=0, episode_step=step,
                         global_step=step+1))
    return rows


@pytest.mark.parametrize('method,objective,critic,frozen', [
    ('dh', 'multi_step_imagined_dynamics_consistency', 'replay_encoded_critic', True),
    ('dq1', 'one_step_dynamics_consistency', 'imagined_multi_position_critic', False),
    ('dqh', 'multi_step_imagined_dynamics_consistency', 'imagined_multi_position_critic', False),
])
def test_method_objective_contract(method, objective, critic, frozen):
    settings = config(method)
    assert (settings['dynamics_objective'], settings['critic_objective'],
            settings['freeze_q']) == (objective, critic, frozen)
    assert (settings['rollout_horizon'], settings['temporal_discount'],
            settings['normalization_mode']) == (3, .5, 'horizon')


def test_nominal_identity_uses_nominal_physics_without_shift():
    settings = dict(config('dqh'), environment_mode='nominal')
    identity = next(item for item in runner.identities(settings)
                    if item['parameter'] == 'torso_mass' and item['severity'] == 1.)
    assert identity['schedule'] == 'nominal'


@pytest.mark.parametrize('budget,suffix', [(3000, ''), (10000, '_10k')])
def test_eight_method_training_configs_cover_requested_milestones(budget, suffix):
    import run_dynamics_only_ttt as d1_runner
    d1 = d1_runner.configuration(SimpleNamespace(config=ROOT/
        f'experiments/nsgym/configs/eight_methods/d1{suffix}.json', command='run'))
    assert d1['episodes_per_stream'] * d1['horizon'] == budget
    assert d1['snapshot_budgets'][-1] == budget
    for method in ('dh', 'dq1', 'dqh'):
        configured, _ = runner.configuration(ROOT/
            f'experiments/nsgym/configs/eight_methods/{method}{suffix}.json')
        assert configured['transitions'] == budget
        assert configured['snapshot_budgets'] == d1['snapshot_budgets']


@pytest.mark.parametrize('strategy,radius,backward', [
    ('adam', 0., 1), ('sam_adam', .01, 2),
])
def test_dh_updates_only_dynamics_and_restores_sam(strategy, radius, backward):
    torch.manual_seed(31)
    agent = SmallAgent()
    identity = dict(parameter='torso_mass', severity=1., adaptation_seed=42000001,
                    method='dh', schedule='nominal')
    adapter = DynamicsCriticAdaptation(agent, config('dh'), identity,
                                       update_strategy=strategy, sam_radius=radius)
    before = deepcopy(agent.model.state_dict())
    traces = []
    adapter.update_hook = traces.append
    for step, row in enumerate(records()):
        adapter.observe(row['observation'], row['action'], row['next_observation'],
                        row['reward'], False, row['truncated'], 0, step, 6., 6.)
    assert (adapter.dynamics_steps, adapter.q_steps, adapter.target_steps) == (1, 0, 0)
    assert adapter.sequence_skips == 2
    assert traces[0]['backward_count'] == backward
    assert traces[0]['sam_restoration_status'] == ('PASS' if radius else 'NOT_APPLICABLE')
    assert traces[0]['q_loss'] is None
    assert not equal_state({k: v for k, v in before.items() if k.startswith('_dynamics.')},
                           {k: v for k, v in agent.model.state_dict().items() if k.startswith('_dynamics.')})
    assert equal_state({k: v for k, v in before.items() if not k.startswith('_dynamics.')},
                       {k: v for k, v in agent.model.state_dict().items() if not k.startswith('_dynamics.')})
    assert not adapter.q_optimizer.state


@pytest.mark.parametrize('method', ['dq1', 'dqh'])
def test_existing_imagined_q_does_not_backpropagate_to_dynamics(method):
    torch.manual_seed(37)
    agent = SmallAgent()
    identity = dict(parameter='torso_mass', severity=1., adaptation_seed=42000001,
                    method=method, schedule='nominal')
    adapter = DynamicsCriticAdaptation(agent, config(method), identity)
    data = records()
    batch = data[:2]
    windows = [data[:3], data[1:4]]
    dynamics, q, _, _ = adapter.losses(batch, windows)
    assert dynamics.requires_grad and q.requires_grad
    q.backward()
    assert all(parameter.grad is None for parameter in adapter.dynamics_params)
    assert all(parameter.grad is None for parameter in agent.model._encoder.parameters())
    assert any(parameter.grad is not None for parameter in adapter.q_params)


def test_dq1_and_dqh_share_q_horizon_positions_and_td_targets():
    torch.manual_seed(39)
    first = SmallAgent()
    second = SmallAgent()
    second.model.load_state_dict(first.model.state_dict())
    identity = dict(parameter='torso_mass', severity=1., adaptation_seed=42000001,
                    schedule='nominal')
    dq1 = DynamicsCriticAdaptation(first, config('dq1'), dict(identity, method='dq1'))
    dqh = DynamicsCriticAdaptation(second, config('dqh'), dict(identity, method='dqh'))
    data = records()
    batch, windows = data[:2], [data[:3], data[1:4]]
    _, q1, logits1, targets1 = dq1.losses(batch, windows)
    _, qh, logitsh, targetsh = dqh.losses(batch, windows)
    assert dq1.objective_config.rollout_horizon == dqh.objective_config.rollout_horizon == 3
    assert targets1.shape == (6, 1)
    torch.testing.assert_close(targets1, targetsh, rtol=0, atol=0)
    torch.testing.assert_close(logits1, logitsh, rtol=0, atol=0)
    torch.testing.assert_close(q1, qh, rtol=0, atol=0)


@pytest.mark.parametrize('method', ['dq1', 'dqh'])
@pytest.mark.parametrize('strategy,radius,backward', [
    ('adam', 0., 2), ('sam_adam', .01, 3),
])
def test_imagined_q_methods_keep_q_adam_and_frozen_modules(method, strategy, radius, backward):
    torch.manual_seed(41)
    agent = SmallAgent()
    identity = dict(parameter='torso_mass', severity=1., adaptation_seed=42000001,
                    method=method, schedule='nominal')
    adapter = DynamicsCriticAdaptation(agent, config(method), identity,
                                       update_strategy=strategy, sam_radius=radius)
    before = deepcopy(agent.model.state_dict())
    traces = []
    adapter.update_hook = traces.append
    for step, row in enumerate(records()):
        adapter.observe(row['observation'], row['action'], row['next_observation'],
                        row['reward'], False, row['truncated'], 0, step, 6., 6.)
    assert (adapter.dynamics_steps, adapter.q_steps, adapter.target_steps) == (1, 1, 1)
    assert traces[0]['backward_count'] == backward
    assert traces[0]['sam_restoration_status'] == ('PASS' if radius else 'NOT_APPLICABLE')
    assert len(traces[0]['q_position_losses']) == 3
    assert all(int(state['step']) == 1 for state in adapter.q_optimizer.state.values())
    for name, value in before.items():
        if not name.startswith(('_dynamics.', '_Qs.', '_detach_Qs_params.', '_target_Qs_params.')):
            assert torch.equal(value, agent.model.state_dict()[name])

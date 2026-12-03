"""CPU numerical contracts for the shared online predictor strategy."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
sys.path.insert(0, str(ROOT / "experiments/nsgym/scripts"))

from research.dynamics_shift.audit import equal_state
from research.dynamics_shift.dynamics_critic import DynamicsCriticAdaptation
from research.dynamics_shift.schedule import expected_updates


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._encoder = torch.nn.Linear(2, 2)
        self._dynamics = torch.nn.Linear(3, 2)
        self._Qs = torch.nn.ModuleList([torch.nn.Linear(3, 3) for _ in range(2)])
        self._detach_Qs_params = self._Qs
        self._target_Qs_params = deepcopy(self._Qs)
        self._reward = torch.nn.Linear(3, 1)
        self._pi = torch.nn.Linear(2, 1)
        self.register_buffer('frozen_buffer', torch.ones(1))
        self.q_calls = 0

    def encode(self, observation, task):
        return self._encoder(observation)

    def next(self, latent, action, task):
        return self._dynamics(torch.cat((latent, action), -1))

    def Q(self, latent, action, task, return_type):
        self.q_calls += 1
        features = torch.cat((latent, action), -1)
        return torch.stack([head(features) for head in self._Qs])

    def soft_update_target_Q(self):
        for target, online in zip(self._target_Qs_params.parameters(), self._Qs.parameters()):
            target.lerp_(online, .1)


class Agent:
    def __init__(self):
        self.model = Model()
        self.discount = .9
        self.cfg = SimpleNamespace(num_bins=3, num_q=2, vmin=-1., vmax=1.,
                                   bin_size=1., tau=.1)
        self.target_calls = 0

    def _td_target(self, next_z, reward, terminal, task):
        self.target_calls += 1
        return reward


CONFIG = dict(horizon=1000, batch_size=4, warmup=64, capacity=1000,
              update_every=25, betas=[.9, .999], eps=1e-8,
              dynamics_lr=1e-4, q_lr=3e-4, dynamics_grad_clip=10.,
              q_grad_clip=20., consistency_coef=1., value_coef=.1,
              evaluation_seeds=[43000001])
IDENTITY = dict(adaptation_seed=42000001, severity=2.,
                parameter='bthigh_damping', method='dynamics_q_118', schedule='fixed')


def prepared(strategy='adam', radius=0., count=75):
    torch.manual_seed(821)
    agent = Agent()
    adapter = DynamicsCriticAdaptation(agent, CONFIG, IDENTITY,
        update_strategy=strategy, sam_radius=radius)
    generator = torch.Generator().manual_seed(822)
    for step in range(count):
        observation = torch.randn(2, generator=generator)
        action = torch.randn(1, generator=generator).tanh()
        successor = torch.randn(2, generator=generator)
        adapter.replay.append(dict(observation=observation, action=action,
            next_observation=successor, reward=float(step % 3) * .1,
            discount=.9, terminated=False, truncated=False, episode=0,
            episode_step=step, global_step=step + 1))
    adapter.transitions = count
    return agent, adapter


def historical_update(adapter):
    """The original DQ update equations, independent of predictor_step."""
    batch = adapter.replay.sample(adapter.rng, CONFIG['batch_size'])
    adapter.dynamics_optimizer.zero_grad(set_to_none=True)
    adapter.q_optimizer.zero_grad(set_to_none=True)
    adapter.model._Qs.train(True)
    dyn, q, _, _ = adapter.losses(batch)
    (CONFIG['consistency_coef'] * dyn).backward()
    torch.nn.utils.clip_grad_norm_(adapter.dynamics_params,
        CONFIG['dynamics_grad_clip'], error_if_nonfinite=True)
    adapter.dynamics_optimizer.step()
    adapter.dynamics_optimizer.zero_grad(set_to_none=True)
    (CONFIG['value_coef'] * q).backward()
    torch.nn.utils.clip_grad_norm_(adapter.q_params,
        CONFIG['q_grad_clip'], error_if_nonfinite=True)
    adapter.q_optimizer.step()
    adapter.q_optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        adapter.model.soft_update_target_Q()
    adapter.model.eval()
    return float(dyn.detach()), float(q.detach())


def test_adam_golden_and_zero_radius_parity():
    actual_agent, actual = prepared()
    reference_agent, reference = prepared()
    zero_agent, zero = prepared('sam_adam', 0.)
    assert equal_state(actual_agent.model.state_dict(), reference_agent.model.state_dict())
    assert equal_state(actual.dynamics_optimizer.state_dict(), zero.dynamics_optimizer.state_dict())
    fixed = deepcopy(actual.fixed_state())
    target_before = deepcopy(actual_agent.model._target_Qs_params.state_dict())
    historical_losses = historical_update(reference)
    actual_losses = actual.update()
    zero.update()
    assert (actual_losses['dynamics_loss'], actual_losses['q_loss']) == pytest.approx(historical_losses)
    for other_agent, other in ((reference_agent, reference), (zero_agent, zero)):
        assert equal_state(actual_agent.model.state_dict(), other_agent.model.state_dict())
        assert equal_state(actual.dynamics_optimizer.state_dict(), other.dynamics_optimizer.state_dict())
        assert equal_state(actual.q_optimizer.state_dict(), other.q_optimizer.state_dict())
    assert equal_state(actual.fixed_state(), fixed)
    for key, value in actual_agent.model._target_Qs_params.state_dict().items():
        torch.testing.assert_close(value, target_before[key].lerp(
            actual_agent.model._detach_Qs_params.state_dict()[key], .1), rtol=0, atol=0)
    assert (actual.dynamics_steps, actual.q_steps, actual.target_steps) == (1, 1, 1)


def test_sam_reuses_first_loss_restores_weights_and_steps_once():
    agent, adapter = prepared('sam_adam', .03)
    before = [p.detach().clone() for p in adapter.dynamics_params]
    fixed = deepcopy(adapter.fixed_state())
    target_before = deepcopy(agent.model._target_Qs_params.state_dict())
    restored_at_step = []
    original_step = adapter.dynamics_optimizer.step

    def checked_step(*args, **kwargs):
        restored_at_step.append(all(torch.equal(p, q) for p, q in
                                    zip(adapter.dynamics_params, before)))
        return original_step(*args, **kwargs)

    adapter.dynamics_optimizer.step = checked_step
    adapter.update()
    assert restored_at_step == [True]
    assert agent.target_calls == agent.model.q_calls == 1
    assert {int(state['step']) for state in adapter.dynamics_optimizer.state.values()} == {1}
    assert {int(state['step']) for state in adapter.q_optimizer.state.values()} == {1}
    assert (adapter.dynamics_steps, adapter.q_steps, adapter.target_steps) == (1, 1, 1)
    assert equal_state(adapter.fixed_state(), fixed)
    for key, value in agent.model._target_Qs_params.state_dict().items():
        torch.testing.assert_close(value, target_before[key].lerp(
            agent.model._detach_Qs_params.state_dict()[key], .1), rtol=0, atol=0)
    with pytest.raises(ValueError, match='strategy or SAM radius mismatch'):
        prepared('adam')[1].load_state_dict(adapter.state_dict())


def test_milestone_counters_serialization_and_evaluation_isolation(tmp_path):
    for milestone, steps in ((0, 0), (300, 10), (750, 28),
                             (1500, 58), (2250, 88), (3000, 118)):
        assert expected_updates(milestone) == steps
    agent, adapter = prepared('sam_adam', .03)
    adapter.update()
    state = adapter.state_dict()
    path = tmp_path / 'adapter.pt'
    torch.save(dict(model=agent.model.state_dict(), adapter=state), path)
    restored = torch.load(path, weights_only=False)
    new_agent, new_adapter = prepared('sam_adam', .03)
    new_agent.model.load_state_dict(restored['model'])
    new_adapter.load_state_dict(restored['adapter'])
    assert equal_state(new_agent.model.state_dict(), agent.model.state_dict())
    assert equal_state(new_adapter.state_dict(), state)
    before = deepcopy(adapter.state_dict()), deepcopy(agent.model.state_dict())
    with adapter.held_out():
        with pytest.raises(RuntimeError, match='cannot update'):
            adapter.update()
    assert equal_state(adapter.state_dict(), before[0])
    assert equal_state(agent.model.state_dict(), before[1])


def test_source_and_nominal_checkpoint_provenance():
    from research.dynamics_shift.checkpoints import file_sha256
    import run_dynamics_q as runner
    sources = runner.sources()
    assert 'tdmpc2/research/dynamics_shift/dynamics_critic.py' in sources
    assert 'tdmpc2/research/dynamics_shift/predictor_update.py' in sources
    for name, digest in sources.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    checkpoint = ROOT / 'results/nsgym/nominal-server4-20261108-nohup-01/checkpoint-000750000/model.pt'
    if checkpoint.exists():
        assert file_sha256(checkpoint) == runner.ttt.SHA
    else:
        pytest.skip('Nominal checkpoint unavailable locally')


def _tree_hash(value):
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for member in item:
                visit(member)
        else:
            digest.update(repr(item).encode())
    visit(value)
    return digest.hexdigest()


def test_evaluation_only_snapshot_payloads(monkeypatch, tmp_path):
    import run_dynamics_q as dq
    import run_dynamics_only_ttt as d
    from research.dynamics_shift.decision import DecisionAdapter

    monkeypatch.setitem(sys.modules, 'training_support', SimpleNamespace(tree_hash=_tree_hash))
    agent, adapter = prepared('sam_adam', .03, count=0)
    path = dq.save_online_snapshot(tmp_path, agent, adapter,
        dict(CONFIG, predictor_update_strategy='sam_adam', sam_radius=.03),
        IDENTITY, {'config': {'task': 'test'}}, _tree_hash(agent.model.state_dict()),
        _tree_hash({}), 3., 3.)
    payload = torch.load(path, weights_only=False)
    assert payload['transitions'] == 0
    assert payload['predictor_optimizer_steps'] == payload['critic_optimizer_steps'] == 0
    assert payload['strategy'] == 'sam_adam' and payload['sam_radius'] == .03
    assert payload['physical_readback'] == dict(actual=3., nominal=3., stage='pre_first_step')
    assert payload['replay_provenance']['sha256'] == _tree_hash([])
    assert payload['checkpoint_sha256'] == dq.ttt.SHA
    assert payload['source_hashes'] == dq.sources()

    c = d.configuration(SimpleNamespace(config=d.DEFAULT, command='run'))
    frozen_agent, _ = prepared(count=0)
    decision_agent, _ = prepared(count=0)
    assert equal_state(frozen_agent.model.state_dict(), decision_agent.model.state_dict())
    frozen = DecisionAdapter(frozen_agent.model, d.settings(c,'decision',42000001),
                             c['consistency_coef'],c['grad_clip'],seed=42000001)
    monkeypatch.setattr(d, 'torch', torch, raising=False)
    monkeypatch.setattr(d, 'tree_hash', _tree_hash, raising=False)
    decision_path = d.snapshot(tmp_path, frozen_agent, frozen, c,
        dict(IDENTITY, synthetic=True), _tree_hash({}), 3., 3., {'fixture.py': 'abc'})
    decision_payload = torch.load(decision_path, weights_only=False)
    assert decision_payload['model'] and decision_payload['adapter']['optimizer'] is not None
    assert decision_payload['predictor_optimizer_steps'] == 0
    assert decision_payload['critic_optimizer_steps'] == 0
    assert decision_payload['source_hashes'] == {'fixture.py': 'abc'}


def test_five_arms_share_initial_model_and_single_stream_selection(monkeypatch, tmp_path):
    import run_dynamics_only_ttt as d
    from research.dynamics_shift.decision import DecisionAdapter
    from research.dynamics_shift.dynamics import DynamicsAdaptation

    c = d.configuration(SimpleNamespace(config=d.DEFAULT, command='run'))
    models = []
    for method, strategy in (('frozen', 'adam'), ('decision', 'adam'),
                             ('decision', 'sam_adam')):
        agent, _ = prepared(count=0)
        cls = DynamicsAdaptation if method == 'frozen' else DecisionAdapter
        cls(agent.model, d.settings(c, method, 42000001),
            c['consistency_coef'], c['grad_clip'], seed=42000001,
            update_strategy=strategy, sam_radius=.03 if strategy == 'sam_adam' else 0.)
        models.append(_tree_hash(agent.model.state_dict()))
    for strategy in ('adam', 'sam_adam'):
        agent, _ = prepared(count=0)
        DynamicsCriticAdaptation(agent, CONFIG, IDENTITY,
            update_strategy=strategy, sam_radius=.03 if strategy == 'sam_adam' else 0.)
        models.append(_tree_hash(agent.model.state_dict()))
    assert len(set(models)) == 1

    selected = []
    monkeypatch.setattr(d, 'run_one', lambda *args: selected.append(args[3:]))
    args = SimpleNamespace(output=tmp_path/'selected', resume=False,
        parameter='bthigh_damping', severity=2., seed=42000001,
        method='decision', schedule='fixed', synthetic=True)
    d.run_experiment(args, c)
    assert selected == [(dict(parameter='bthigh_damping', severity=2.),
                         'decision', 'fixed', 42000001)]


def test_full_model_dynamics_snapshot_loads_as_dynamics_only(monkeypatch, tmp_path):
    import json
    import run_dynamics_only_ttt as d
    from research.dynamics_shift import checkpoints
    from research.dynamics_shift.dynamics import DynamicsAdaptation

    nominal = tmp_path / 'nominal'
    nominal.mkdir()
    agent, _ = prepared(count=0)
    config = dict(task='nsgym-halfcheetah', action_dim=1, obs_shape={'state': [2]},
                  latent_dim=2)
    torch.save({'model': agent.model.state_dict()}, nominal/'model.pt')
    torch.save({'optim': {}, 'pi_optim': {}, 'scale': {}}, nominal/'optimizers.pt')
    metadata = dict(config=config, model_sha256=checkpoints.file_sha256(nominal/'model.pt'),
                    optimizer_sha256=checkpoints.file_sha256(nominal/'optimizers.pt'))
    (nominal/'metadata.json').write_text(json.dumps(metadata))
    c = d.configuration(SimpleNamespace(config=d.DEFAULT, command='run'))
    adapter = DynamicsAdaptation(agent.model, d.settings(c,'decision',42000001),
        c['consistency_coef'], c['grad_clip'], seed=42000001)
    payload = dict(identity=dict(IDENTITY, synthetic=False), configuration=c,
        checkpoint_sha256=metadata['model_sha256'], model=agent.model.state_dict(),
        adapter=adapter.state_dict(), fixed_hash='fixture', model_hash='fixture')
    path = tmp_path/'snapshot.pt'
    torch.save(payload, path)

    def build(_config, state):
        result = Model()
        result.load_state_dict(state)
        result.requires_grad_(False)
        result.eval()
        return result

    monkeypatch.setattr(checkpoints, '_model', build)
    loaded = checkpoints.load_checkpoint(nominal, path)
    assert loaded.descriptor.format == 'dynamics_only'
    assert equal_state(loaded.model.state_dict(), agent.model.state_dict())
    corrupted = deepcopy(payload)
    corrupted['model']['_reward.weight'] = corrupted['model']['_reward.weight'] + 1
    bad_path = tmp_path/'bad.pt'
    torch.save(corrupted, bad_path)
    with pytest.raises(ValueError, match='full model differs'):
        checkpoints.load_checkpoint(nominal, bad_path)


def test_dq_single_shift_run_does_not_require_smoke(monkeypatch, tmp_path):
    import run_dynamics_q as runner
    config, _ = runner.configuration()
    calls = []
    monkeypatch.setattr(runner, 'train_one',
        lambda _args, _config, identity, _output, budget:
            calls.append((identity['parameter'], identity['severity'],
                          identity['adaptation_seed'], budget)))
    args = SimpleNamespace(command='run', parameter='bthigh_damping',
        severity=2., seed=42000001, smoke_result=None,
        output=tmp_path/'dq-run', resume=False,
        reference=tmp_path/'reference', ttt_runs=tmp_path/'ttt-runs')
    assert runner.train(args, config) == 'PASS'
    assert calls == [('bthigh_damping', 2., 42000001, 3000)]

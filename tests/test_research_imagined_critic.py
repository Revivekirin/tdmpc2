"""Imagined critic alignment and gradient isolation on deterministic small models."""

from pathlib import Path
import sys
from types import SimpleNamespace
from copy import deepcopy

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/nsgym/scripts"))
from common import math
from research.dynamics_shift.objectives import (
    DynamicsObjectiveConfig, imagined_multi_position_critic_loss,
    replay_encoded_critic_loss,
)
from research.dynamics_shift.dynamics_critic import DynamicsCriticAdaptation


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dynamics = torch.nn.Linear(3, 2, bias=False)
        self.critic = torch.nn.Linear(3, 6, bias=False)

    def next(self, latent, action, task):
        assert task is None
        return self.dynamics(torch.cat((latent, action), -1))

    def Q(self, latent, action, task, return_type):
        assert task is None and return_type == "all"
        return self.critic(torch.cat((latent, action), -1)).reshape(2, len(latent), 3)


CFG = SimpleNamespace(num_bins=3, vmin=-1., vmax=1., bin_size=1.)


def test_matrix_accepts_independent_objective_selectors():
    for dynamics in ("one_step_dynamics_consistency", "multi_step_imagined_dynamics_consistency"):
        for critic in ("replay_encoded_critic", "imagined_multi_position_critic"):
            cfg = DynamicsObjectiveConfig.from_mapping(dict(
                dynamics_objective=dynamics, critic_objective=critic,
                rollout_horizon=3 if dynamics != "one_step_dynamics_consistency" or
                                  critic != "replay_encoded_critic" else 1,
                temporal_discount=.5, normalization_mode="horizon"))
            assert (cfg.dynamics_objective, cfg.critic_objective) == (dynamics, critic)


def test_h1_critic_matches_replay_loss_and_logits():
    torch.manual_seed(3)
    model = Model()
    z = torch.randn(4, 2)
    action = torch.randn(4, 1)
    target = torch.randn(4, 1)
    expected, expected_logits = replay_encoded_critic_loss(model, z, action, target, CFG)
    actual, logits = imagined_multi_position_critic_loss(
        model, z, action.unsqueeze(0), target.unsqueeze(0), CFG, .7, "horizon")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(logits[0], expected_logits, rtol=0, atol=0)


def test_each_position_uses_its_own_target_and_detaches_imagined_latents():
    torch.manual_seed(11)
    model = Model()
    z = torch.randn(2, 2, requires_grad=True)
    actions = torch.randn(3, 2, 1)
    targets = torch.tensor([[[.2], [-.1]], [[.6], [.3]], [[-.5], [.8]]])
    mask = torch.tensor([[True, True], [True, False], [True, True]])
    rho = .5
    loss, logits = imagined_multi_position_critic_loss(model, z, actions, targets,
                                                        CFG, rho, "valid_steps", mask)
    expected = sum(rho ** k * sum(
        math.soft_ce(logits[k, head], targets[k], CFG).squeeze(-1) * mask[k]
        for head in range(2)).sum() / 2 for k in range(3)) / mask.sum()
    torch.testing.assert_close(loss, expected)
    imagined = z.detach()
    for k in range(3):
        if k:
            imagined = model.next(imagined, actions[k - 1], None)
        torch.testing.assert_close(logits[k], model.Q(imagined.detach(), actions[k], None, "all"))
    loss.backward()
    assert z.grad is None
    assert all(p.grad is None for p in model.dynamics.parameters())
    assert any(p.grad is not None for p in model.critic.parameters())


def test_no_valid_critic_position_is_rejected():
    model = Model()
    with pytest.raises(ValueError, match="valid position"):
        imagined_multi_position_critic_loss(model, torch.zeros(2, 2),
            torch.zeros(2, 2, 1), torch.zeros(2, 2, 1), CFG, .5,
            "valid_steps", torch.zeros(2, 2, dtype=torch.bool))


class AdapterModel(torch.nn.Module):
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
        return torch.stack([head(torch.cat((latent, action), -1)) for head in self._Qs])

    def soft_update_target_Q(self):
        for target, online in zip(self._target_Qs_params.parameters(), self._Qs.parameters()):
            target.lerp_(online, .1)


class AdapterAgent:
    def __init__(self):
        self.model = AdapterModel()
        self.discount = .9
        self.cfg = SimpleNamespace(num_bins=3, num_q=2, vmin=-1., vmax=1.,
                                   bin_size=1., tau=.1)

    def _td_target(self, next_z, reward, terminal, task):
        return reward + .9 * (1 - terminal) * next_z[:, :1]


@pytest.mark.parametrize("dynamics", ["one_step_dynamics_consistency",
                                           "multi_step_imagined_dynamics_consistency"])
def test_imagined_critic_adapter_updates_and_roundtrips(dynamics):
    torch.manual_seed(19)
    config = dict(dynamics_objective=dynamics, critic_objective="imagined_multi_position_critic",
                  rollout_horizon=2, temporal_discount=.5, normalization_mode="valid_steps",
                  horizon=4, batch_size=2, warmup=2, capacity=10, update_every=1,
                  betas=[.9, .999], eps=1e-8, dynamics_lr=1e-4, q_lr=3e-4,
                  dynamics_grad_clip=10., q_grad_clip=20., consistency_coef=1.,
                  value_coef=.1, evaluation_seeds=[101])
    identity = dict(adaptation_seed=1, severity=.5, parameter="damping")
    agent = AdapterAgent()
    initial = deepcopy(agent.model.state_dict())
    adapter = DynamicsCriticAdaptation(agent, config, identity)
    for step in range(4):
        obs = torch.tensor([.1 + step * .01, -.2])
        nxt = torch.tensor([.11 + step * .01, -.2])
        adapter.observe(obs, torch.tensor([.2]), nxt, .1 * step,
                        False, step == 3, 0, step, 3., 6.)
    assert adapter.dynamics_steps == adapter.q_steps == adapter.target_steps == 2
    assert adapter.sequence_skips == 1
    assert adapter.sampled_real_transitions == 4
    assert adapter.sampled_sequence_windows == 4
    assert adapter.supervised_critic_positions == 8
    assert adapter.supervised_dynamics_positions == (8 if dynamics.startswith("multi") else 4)
    windows = adapter.replay.contiguous_sequences(2)[::2]
    with torch.no_grad():
        batch = [window[0] for window in windows]
        _, _, _, aligned_targets = adapter.losses(batch, windows)
        real_successors = torch.stack([window[k]["next_observation"] for k in range(2) for window in windows])
        real_rewards = torch.tensor([[window[k]["reward"]] for k in range(2) for window in windows])
        expected_targets = agent._td_target(agent.model.encode(real_successors, None),
                                            real_rewards, torch.zeros_like(real_rewards), None)
        torch.testing.assert_close(aligned_targets, expected_targets, rtol=0, atol=0)
    assert all(torch.equal(initial[k], agent.model.state_dict()[k]) for k in initial
               if k.startswith(("_encoder.", "_reward.", "_pi.")))
    restored_agent = AdapterAgent()
    restored_agent.model.load_state_dict(initial)
    restored = DynamicsCriticAdaptation(restored_agent, config, identity)
    restored_agent.model.load_state_dict(agent.model.state_dict())
    restored.load_state_dict(adapter.state_dict())
    assert restored.state_dict()["sampling_counts"] == adapter.state_dict()["sampling_counts"]


@pytest.mark.parametrize("task", ["halfcheetah", "reacher"])
@pytest.mark.parametrize("cell", ["B", "D"])
def test_real_world_model_imagined_critic_one_update(task, cell):
    if task == "halfcheetah":
        import run_halfcheetah_objective_matrix as runner
        import run_dynamics_q as historical
        config, _ = runner.configuration(
            Path(__file__).resolve().parents[1] /
            f"experiments/nsgym/configs/objective_matrix/halfcheetah-{cell}.json")
        observation_size, action_size = 17, 6
    else:
        import run_reacher_objective_matrix as runner
        import run_reacher_dynamics_q as historical
        config, _ = runner.contract(
            Path(__file__).resolve().parents[1] /
            f"experiments/nsgym/configs/objective_matrix/reacher-{cell}.json")
        observation_size, action_size = 10, 2
    pytest.importorskip("tensordict")
    agent = historical.cpu_agent()
    identity = dict(parameter="bthigh_damping" if task == "halfcheetah" else "joint0_damping",
                    severity=.5, adaptation_seed=config["adaptation_seeds"][0])
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        adapter = DynamicsCriticAdaptation(agent, config, identity)
        fixed = deepcopy(adapter.fixed_state())
        observation = torch.linspace(-.2, .2, observation_size)
        for index in range(75):
            episode, step = divmod(index, config["horizon"])
            action = torch.linspace(-.3, .3, action_size)
            next_observation = observation + .001
            adapter.replay.append(dict(observation=observation.clone(), action=action,
                next_observation=next_observation.clone(), reward=.01 * step,
                discount=float(agent.discount), terminated=False,
                truncated=step + 1 == config["horizon"], episode=episode,
                episode_step=step, global_step=index + 1))
            observation = (torch.linspace(.1, .5, observation_size)
                           if step + 1 == config["horizon"] else next_observation)
        adapter.transitions = 75
        adapter.update()
        assert adapter.dynamics_steps == adapter.q_steps == adapter.target_steps == 1
        assert adapter.sampled_sequence_windows == config["batch_size"]
        assert adapter.supervised_critic_positions == config["batch_size"] * 3
        assert adapter.supervised_dynamics_positions == config["batch_size"] * (3 if cell == "D" else 1)
        assert all(len(window) == 3 and window[1] == window[0] + 1 and
                   window[2] == window[1] + 1 for window in adapter.last_sequence_steps)
        # The reset boundary lies between global steps H and H+1; a window
        # ending exactly at H is still a valid final transition.
        assert all(not (window[0] <= config["horizon"] < window[-1])
                   for window in adapter.last_sequence_steps)
        for name, value in fixed.items():
            torch.testing.assert_close(adapter.fixed_state()[name], value, rtol=0, atol=0)
    finally:
        torch.set_num_threads(old_threads)

"""One-step Dynamics+Q ablation; original TD-MPC2 targets and categorical loss."""
from contextlib import contextmanager
from copy import deepcopy
import math as scalar_math
import random
import time

import torch

from common import math
from .audit import ParameterInvarianceAudit, equal_state
from .objectives import (DEFAULT_OBJECTIVES, DynamicsObjectiveConfig,
                         MultiStepDynamicsConsistency, ObjectiveHooks,
                         imagined_multi_position_critic_loss, replay_encoded_critic_loss)
from .replay import AdaptationReplayBuffer
from .schedule import UpdateSchedule, expected_updates
from .predictor_update import predictor_step
from .training_protocol import ForwardCounter


class DynamicsCriticAdaptation:
    """Two fresh Adams, one shared real-transition batch per scheduled event.

    Q sees detached *actual* latents. It never trains encoder/dynamics/reward/pi.
    Observing an explicit final next observation avoids crossing reset boundaries.
    """
    def __init__(self, agent, config, identity, *, objectives: ObjectiveHooks | None = None,
                 update_strategy="adam", sam_radius=0.):
        if (update_strategy not in ("adam", "sam_adam") or
                not 0 <= sam_radius < float("inf") or
                (update_strategy == "adam" and sam_radius != 0.)):
            raise ValueError("Invalid predictor strategy or SAM radius")
        objective_config = DynamicsObjectiveConfig.from_mapping(config)
        multi_step = objective_config.dynamics_objective == "multi_step_imagined_dynamics_consistency"
        imagined_critic = objective_config.critic_objective == "imagined_multi_position_critic"
        self.train_q = not config.get('freeze_q', False)
        if not self.train_q and (not multi_step or imagined_critic):
            raise ValueError('Frozen Q is supported only for multi-step dynamics consistency')
        if (multi_step or imagined_critic) and objectives is not None:
            raise ValueError("Custom objective overrides are unsupported with sequence objectives")
        if (multi_step or imagined_critic) and objective_config.rollout_horizon > config['horizon']:
            raise ValueError("Rollout horizon cannot exceed the episode horizon")
        self.agent, self.model, self.config = agent, agent.model, dict(config)
        self.update_strategy, self.sam_radius = update_strategy, sam_radius
        self.identity = dict(identity)
        self.objective_config = objective_config
        self.multi_step = multi_step
        self.imagined_critic = imagined_critic
        self.needs_sequences = multi_step or imagined_critic
        self.objectives = (ObjectiveHooks(MultiStepDynamicsConsistency(
            objective_config.rollout_horizon, objective_config.temporal_discount,
            objective_config.normalization_mode), replay_encoded_critic_loss)
            if multi_step else DEFAULT_OBJECTIVES if objectives is None else objectives)
        self.device = next(self.model.parameters()).device
        self.model.requires_grad_(False)
        self.model._dynamics.requires_grad_(True)
        self.model._Qs.requires_grad_(self.train_q)
        self.model.eval()
        self.dynamics_params = list(self.model._dynamics.parameters())
        self.q_params = list(self.model._Qs.parameters())
        assert not {id(p) for p in self.dynamics_params} & {id(p) for p in self.q_params}
        adam = dict(betas=tuple(config['betas']), eps=config['eps'], weight_decay=0.)
        self.dynamics_optimizer = torch.optim.Adam(self.dynamics_params, lr=config['dynamics_lr'], **adam)
        self.q_optimizer = torch.optim.Adam(self.q_params, lr=config['q_lr'], **adam)
        self.replay = AdaptationReplayBuffer(maxlen=config['capacity'])
        self.rng = random.Random(identity['adaptation_seed'])
        self.schedule = UpdateSchedule(self.config, 'update_every')
        self.transitions = self.dynamics_steps = self.q_steps = self.target_steps = 0
        self.update_seconds = 0.
        self.evaluating = False
        self.initial_model = deepcopy(self.model.state_dict())
        self.audit = ParameterInvarianceAudit(self.model,
            ('_dynamics.', '_Qs.', '_detach_Qs_params.', '_target_Qs_params.') if self.train_q
            else ('_dynamics.',))
        self.initial_fixed = self.audit.initial_fixed
        self.last_metrics = {}
        self.update_hook = None
        self.diagnostic_interval = None
        self.fixed_probe_batch = None
        self.fixed_probe_sequences = None
        self.last_sample_steps = []
        self.last_sequence_steps = []
        self.sequence_skips = 0
        self.sampled_real_transitions = self.sampled_sequence_windows = 0
        self.sampled_sequence_transitions = 0
        self.supervised_dynamics_positions = self.supervised_critic_positions = 0
        assert agent.cfg.num_bins > 1 and agent.cfg.num_q >= 2

    def fixed_state(self):
        # _detach_Qs_params aliases online Q storage; it is not another optimizer.
        return self.audit.fixed_state()

    def assert_fixed(self):
        self.audit.assert_fixed(self.initial_fixed, 'Frozen parameter/buffer changed')
        trainable = {id(p) for p in self.dynamics_params + self.q_params}
        assert all(p.grad is None for p in self.model.parameters() if id(p) not in trainable)

    def observe(self, observation, action, next_observation, reward, terminated, truncated,
                episode, episode_step, actual_parameter, nominal_parameter):
        if self.evaluating:
            raise RuntimeError('Held-out evaluation cannot write replay')
        assert self.identity['adaptation_seed'] not in self.config['evaluation_seeds']
        assert episode == self.transitions // self.config['horizon']
        assert episode_step == self.transitions % self.config['horizon']
        assert bool(truncated) == (episode_step + 1 == self.config['horizon'])
        assert not terminated, 'HalfCheetah continuing-task contract rejects true termination'
        assert scalar_math.isfinite(reward)
        assert abs(actual_parameter - nominal_parameter * self.identity['severity']) < 1e-10
        tensors = [torch.as_tensor(x, dtype=torch.float32).detach().cpu().clone()
                   for x in (observation, action, next_observation)]
        assert all(torch.isfinite(x).all() for x in tensors)
        record = dict(observation=tensors[0], action=tensors[1], next_observation=tensors[2],
                      reward=float(reward), discount=float(self.agent.discount), terminated=bool(terminated),
                      truncated=bool(truncated), episode=episode, episode_step=episode_step,
                      global_step=self.transitions + 1, adaptation_seed=self.identity['adaptation_seed'],
                      parameter=self.identity['parameter'], severity=self.identity['severity'],
                      actual_parameter=float(actual_parameter), nominal_parameter=float(nominal_parameter))
        self.replay.append(record)
        self.transitions += 1
        self.last_metrics = {}
        if self.schedule.due(len(self.replay), self.transitions):
            if self.needs_sequences and len(self.replay.contiguous_sequences(
                    self.objective_config.rollout_horizon)) < self.config['batch_size']:
                self.sequence_skips += 1
            else:
                self.last_metrics = self.update()
        return self.last_metrics

    def _sequence_tensors(self, sequences):
        horizon = self.objective_config.rollout_horizon
        if not sequences or any(len(window) != horizon for window in sequences):
            raise ValueError("Expected full contiguous sequence windows")
        for window in sequences:
            for previous, current in zip(window, window[1:]):
                if previous['episode'] != current['episode'] or \
                        previous['episode_step'] + 1 != current['episode_step'] or \
                        previous['global_step'] + 1 != current['global_step'] or \
                        previous['terminated'] or previous['truncated'] or \
                        not torch.equal(previous['next_observation'], current['observation']):
                    raise ValueError("Sequence crosses an episode boundary or missing step")
        initial_obs = torch.stack([window[0]['observation'] for window in sequences]).to(self.device)
        actions = torch.stack([torch.stack([window[step]['action'] for window in sequences])
                               for step in range(horizon)]).to(self.device)
        next_obs = torch.stack([torch.stack([window[step]['next_observation'] for window in sequences])
                                for step in range(horizon)]).to(self.device)
        with torch.no_grad():
            initial_z = self.model.encode(initial_obs, None)
            targets = self.model.encode(next_obs.flatten(0, 1), None).reshape(
                horizon, len(sequences), -1)
        valid_mask = torch.ones(actions.shape[:2], device=self.device, dtype=torch.bool)
        return initial_z, actions, targets, valid_mask

    def losses(self, batch, sequences=None, *, predictor_closure=False):
        obs, action, nxt = [torch.stack([r[k] for r in batch]).to(self.device)
                            for k in ('observation', 'action', 'next_observation')]
        reward, terminal = [torch.tensor([[r[k]] for r in batch], device=self.device, dtype=torch.float32)
                            for k in ('reward', 'terminated')]
        assert all(r['discount'] == float(self.agent.discount) for r in batch)
        with torch.no_grad():
            z = self.model.encode(obs, None)
            next_z = self.model.encode(nxt, None)
            # Original method: real reward + gamma*(1-terminal)*min(two target heads).
            target = self.agent._td_target(next_z, reward, terminal, None)
        assert target.shape == reward.shape and torch.isfinite(target).all()
        dynamics_inputs = None
        if self.multi_step:
            if sequences is None:
                raise ValueError("Multi-step dynamics requires contiguous sequences")
            if self.objective_config.rollout_horizon == 1:
                if any(len(window) != 1 for window in sequences):
                    raise ValueError("H=1 requires one transition per sequence")
                sequence_rows = [window[0] for window in sequences]
                if len(sequence_rows) != len(batch) or any(a is not b for a, b in zip(sequence_rows, batch)):
                    raise ValueError("H=1 parity requires the shared transition batch")
                dyn = self.objectives.dynamics(self.model, z, action.unsqueeze(0),
                                               next_z.unsqueeze(0))
                dynamics_inputs = (z, action.unsqueeze(0), next_z.unsqueeze(0))
            else:
                initial_z, actions, targets, valid_mask = self._sequence_tensors(sequences)
                dyn = self.objectives.dynamics(self.model, initial_z, actions, targets, valid_mask)
                dynamics_inputs = (initial_z, actions, targets, valid_mask)
        else:
            dyn = self.objectives.dynamics(self.model, z, action, next_z)
            dynamics_inputs = (z, action, next_z)
        if self.imagined_critic:
            if sequences is None:
                raise ValueError("Imagined critic requires contiguous sequences")
            if self.objective_config.rollout_horizon == 1:
                if len(sequences) != len(batch) or any(len(w) != 1 or w[0] is not row
                                                     for w, row in zip(sequences, batch)):
                    raise ValueError("H=1 requires the shared transition batch")
                initial_z, sequence_actions = z, action.unsqueeze(0)
                q_targets = target.unsqueeze(0)
                valid_mask = torch.ones((1, len(batch)), device=self.device, dtype=torch.bool)
            else:
                initial_z, sequence_actions, _, valid_mask = self._sequence_tensors(sequences)
                successors = torch.stack([torch.stack([w[k]['next_observation'] for w in sequences])
                                          for k in range(self.objective_config.rollout_horizon)]).to(self.device)
                rewards = torch.tensor([[[w[k]['reward']] for w in sequences]
                                        for k in range(self.objective_config.rollout_horizon)],
                                       device=self.device, dtype=torch.float32)
                terminals = torch.tensor([[[w[k]['terminated']] for w in sequences]
                                          for k in range(self.objective_config.rollout_horizon)],
                                         device=self.device, dtype=torch.float32)
                assert all(w[k]['discount'] == float(self.agent.discount) for w in sequences
                           for k in range(self.objective_config.rollout_horizon))
                with torch.no_grad():
                    next_latents = self.model.encode(successors.flatten(0, 1), None)
                    q_targets = self.agent._td_target(next_latents, rewards.flatten(0, 1),
                                                      terminals.flatten(0, 1), None).reshape_as(rewards)
            q, position_logits = imagined_multi_position_critic_loss(
                self.model, initial_z, sequence_actions, q_targets, self.agent.cfg,
                self.objective_config.temporal_discount, self.objective_config.normalization_mode,
                valid_mask)
            logits = position_logits.permute(1, 0, 2, 3).reshape(
                self.agent.cfg.num_q, -1, self.agent.cfg.num_bins)
            target = q_targets.flatten(0, 1)
        else:
            q, logits = self.objectives.critic(self.model, z, action, target, self.agent.cfg)
        assert logits.shape == (self.agent.cfg.num_q, target.shape[0], self.agent.cfg.num_bins)
        assert torch.isfinite(dyn) and torch.isfinite(q)
        if not predictor_closure:
            return dyn, q, logits, target
        first = True
        def predictor_loss():
            nonlocal first
            if first:
                first = False
                return dyn
            return self.objectives.dynamics(self.model, *dynamics_inputs)
        return dyn, q, logits, target, predictor_loss

    def update(self):
        if not self.train_q:
            return self._update_frozen_q()
        if self.evaluating:
            raise RuntimeError('Held-out evaluation cannot update')
        assert self.transitions % self.config['update_every'] == 0
        expected = self.schedule.expected_updates(self.transitions)
        assert self.dynamics_steps == self.q_steps == expected - 1 - self.sequence_skips, 'Repeated/unscheduled update'
        batch = self.replay.sample(self.rng, self.config['batch_size'])
        self.last_sample_steps = [r['global_step'] for r in batch]
        instrumented = self.update_hook is not None
        sequences = None
        if self.needs_sequences:
            horizon = self.objective_config.rollout_horizon
            sequences = ([(row,) for row in batch] if horizon == 1 else
                         self.replay.sample_sequences(self.rng, self.config['batch_size'], horizon))
            self.last_sequence_steps = [[row['global_step'] for row in window] for window in sequences]
        diagnostic_due = (self.update_hook is not None and self.diagnostic_interval and
                          (self.dynamics_steps + 1) % self.diagnostic_interval == 0)
        if diagnostic_due and self.fixed_probe_batch is None:
            self.fixed_probe_batch = deepcopy(batch)
            self.fixed_probe_sequences = deepcopy(sequences)
        diagnostic_before = self._fixed_probe() if diagnostic_due else None
        assert max(self.last_sample_steps) <= self.transitions
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        self.dynamics_optimizer.zero_grad(set_to_none=True)
        self.q_optimizer.zero_grad(set_to_none=True)
        # Dynamics remains eval-mode, as in predictor-only TTT. Online Q uses
        # original training dropout; target Q stays in eval-mode.
        self.model._Qs.train(True)
        forward_counter = ForwardCounter(self.model).start() if instrumented else None
        try:
            dyn, q, logits, target, predictor_loss = self.losses(
                batch, sequences, predictor_closure=True)
            horizon_losses = None
            q_position_losses = None
            if instrumented:
                with torch.no_grad():
                    if self.multi_step:
                        # Use the same sampled sequence windows as the objective.
                        z, actions, targets, mask = self._sequence_tensors(sequences)
                        predicted = z
                        horizon_losses = []
                        for position in range(actions.shape[0]):
                            predicted = self.model.next(predicted, actions[position], None)
                            error = (predicted - targets[position]).square().mean(-1)
                            horizon_losses.append(float(error[mask[position]].mean()))
                    else:
                        horizon_losses = [float(dyn.detach())]
                    positions = self.objective_config.rollout_horizon if self.imagined_critic else 1
                    batch_size = len(batch) if not self.imagined_critic else len(sequences)
                    q_position_losses = []
                    for position in range(positions):
                        low, high = position * batch_size, (position + 1) * batch_size
                        q_position_losses.append(float(torch.stack([
                            math.soft_ce(head[low:high], target[low:high], self.agent.cfg).mean()
                            for head in logits]).mean()))
            trace = predictor_step(
                self.dynamics_params, self.dynamics_optimizer, predictor_loss,
                strategy=self.update_strategy, sam_radius=self.sam_radius,
                consistency_coef=self.config['consistency_coef'],
                clip_norm=self.config['dynamics_grad_clip'],
                synchronize_timing=instrumented)
            assert all(p.grad is None for p in self.q_params), 'Dynamics loss leaked into Q'
            dn = trace.preclip_norm
            self.dynamics_optimizer.zero_grad(set_to_none=True)
            q_started = time.perf_counter() if instrumented else None
            (self.config['value_coef'] * q).backward()
            assert all(p.grad is None for p in self.dynamics_params), 'Q loss leaked into dynamics'
            qn = torch.nn.utils.clip_grad_norm_(self.q_params, self.config['q_grad_clip'], error_if_nonfinite=True)
            q_before = [parameter.detach().clone() for parameter in self.q_params] if instrumented else None
            q_clipped = (float(torch.sqrt(sum(parameter.grad.detach().square().sum()
                                          for parameter in self.q_params))) if instrumented else None)
            self.q_optimizer.step()
            if instrumented and self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            q_runtime = time.perf_counter() - q_started if instrumented else None
            if instrumented:
                with torch.no_grad():
                    q_update_norm = float(torch.sqrt(sum((parameter - old).square().sum()
                                                        for parameter, old in zip(self.q_params, q_before))))
                    q_parameter_norm = float(torch.sqrt(sum(parameter.square().sum()
                                                           for parameter in self.q_params)))
                    dynamics_initial_displacement = float(torch.sqrt(sum(
                        (parameter - self.initial_model[name]).square().sum()
                        for name, parameter in self.model.state_dict().items()
                        if name.startswith('_dynamics.') and parameter.is_floating_point())))
                    q_initial_displacement = float(torch.sqrt(sum(
                        (parameter - self.initial_model[name]).square().sum()
                        for name, parameter in self.model.state_dict().items()
                        if name.startswith('_Qs.') and parameter.is_floating_point())))
            self.q_optimizer.zero_grad(set_to_none=True)
            self.dynamics_steps += 1
            self.q_steps += 1
            with torch.no_grad():
                target_before = deepcopy(self.model._target_Qs_params.state_dict())
                self.model.soft_update_target_Q()
                online = self.model._detach_Qs_params.state_dict()
                for key, value in self.model._target_Qs_params.state_dict().items():
                    if isinstance(value, torch.Tensor):
                        expected_target = target_before[key].lerp(online[key], self.agent.cfg.tau)
                        assert torch.allclose(value, expected_target), 'Target Q did not follow original EMA'
            self.target_steps += 1
            self.sampled_real_transitions += len(batch)
            self.sampled_sequence_windows += len(sequences) if sequences is not None else 0
            self.sampled_sequence_transitions += (len(sequences) * self.objective_config.rollout_horizon
                                                  if sequences is not None else 0)
            self.supervised_dynamics_positions += (len(batch) if not self.multi_step else
                                                   len(sequences) * self.objective_config.rollout_horizon)
            self.supervised_critic_positions += (len(batch) if not self.imagined_critic else
                                                 len(sequences) * self.objective_config.rollout_horizon)
        finally:
            if forward_counter is not None:
                forward_counter.stop()
            self.model.eval()
        self.assert_fixed()
        diagnostic_after = self._fixed_probe() if diagnostic_due else None
        diagnostic = None
        if diagnostic_due:
            diagnostic = dict(fixed_probe_dynamics_loss_before=diagnostic_before[0],
                              fixed_probe_dynamics_loss_after=diagnostic_after[0],
                              fixed_probe_q_loss_before=diagnostic_before[1],
                              fixed_probe_q_loss_after=diagnostic_after[1],
                              functional_prediction_change_l2=float(
                                  (diagnostic_after[2] - diagnostic_before[2]).norm()),
                              dynamics_component_gradient_norm=diagnostic_after[3],
                              q_component_gradient_norm=diagnostic_after[4],
                              component_gradient_alignment=None,
                              alignment_reason='DISJOINT_TRAINABLE_PARAMETER_SETS',
                              dynamics_optimizer_moments=self._moment_stats(self.dynamics_optimizer),
                              q_optimizer_moments=self._moment_stats(self.q_optimizer))
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.update_seconds += time.perf_counter() - started
        with torch.no_grad():
            decoded = math.two_hot_inv(logits, self.agent.cfg)
            probabilities = logits.softmax(-1)
            entropy = -(probabilities * logits.log_softmax(-1)).sum(-1).mean()
        metrics = dict(dynamics_loss=float(dyn.detach()), q_loss=float(q.detach()),
                    dynamics_gradient_norm=float(dn), q_gradient_norm=float(qn),
                    q_prediction=float(decoded.mean()), q_target=float(target.mean()),
                    q_entropy=float(entropy), q_disagreement=float(decoded.std(0).mean()))
        if instrumented:
            self.update_hook(dict(environment_step=self.transitions,
                dynamics_optimizer_step=self.dynamics_steps, q_optimizer_step=self.q_steps,
                dynamics_loss=float(dyn.detach()), dynamics_horizon_losses=horizon_losses,
                q_loss=float(q.detach()), q_position_losses=q_position_losses,
                objective_coefficients=dict(dynamics=self.config['consistency_coef'],
                                            q=self.config['value_coef']),
                loss_component_definition='raw_unweighted_mean_per_horizon_or_q_position; total_loss_uses_configured_discount_and_normalization',
                dynamics_raw_gradient_norm=trace.raw_gradient_norm,
                dynamics_postclip_gradient_norm=trace.clipped_gradient_norm,
                dynamics_parameter_update_norm=trace.displacement_norm,
                dynamics_parameter_norm=trace.parameter_norm,
                dynamics_displacement_from_initial=dynamics_initial_displacement,
                q_raw_gradient_norm=float(qn), q_postclip_gradient_norm=q_clipped,
                q_parameter_update_norm=q_update_norm, q_parameter_norm=q_parameter_norm,
                q_displacement_from_initial=q_initial_displacement,
                dynamics_learning_rate=self.dynamics_optimizer.param_groups[0]['lr'],
                q_learning_rate=self.q_optimizer.param_groups[0]['lr'],
                sampled_batch_steps=list(self.last_sample_steps),
                sampled_sequence_steps=list(self.last_sequence_steps),
                valid_real_transitions=len(batch),
                valid_sequence_transitions=(len(sequences) * self.objective_config.rollout_horizon
                                            if sequences is not None else 0),
                forward_count=sum(forward_counter.counts.values()),
                forward_components=forward_counter.counts,
                forward_count_scope='top_level_component_module_calls',
                predictor_loss_closure_calls=2 if self.update_strategy == 'sam_adam' and self.sam_radius > 0 else 1,
                backward_count=3 if self.update_strategy == 'sam_adam' and self.sam_radius > 0 else 2,
                optimizer_runtime_seconds=trace.wall_time,
                q_optimizer_runtime_seconds=q_runtime,
                sam_radius=self.sam_radius, sam_perturbation_norm=trace.epsilon_norm,
                sam_base_loss=trace.loss, sam_perturbed_loss=trace.perturbed_loss,
                sam_raw_gradient_norm=trace.raw_gradient_norm,
                sam_gradient_norm=trace.sam_gradient_norm,
                sam_gradient_cosine=trace.raw_sam_gradient_cosine,
                sam_restoration_status=trace.restoration_status,
                diagnostic=diagnostic))
        return metrics

    def _update_frozen_q(self):
        """Use the existing D objective and predictor Adam/SAM, leaving all Q state frozen."""
        if self.evaluating:
            raise RuntimeError('Held-out evaluation cannot update')
        assert self.transitions % self.config['update_every'] == 0
        expected = self.schedule.expected_updates(self.transitions)
        assert self.dynamics_steps == expected - 1 - self.sequence_skips
        assert self.q_steps == self.target_steps == 0
        batch = self.replay.sample(self.rng, self.config['batch_size'])
        horizon = self.objective_config.rollout_horizon
        sequences = ([(row,) for row in batch] if horizon == 1 else
                     self.replay.sample_sequences(self.rng, self.config['batch_size'], horizon))
        self.last_sample_steps = [row['global_step'] for row in batch]
        self.last_sequence_steps = [[row['global_step'] for row in window] for window in sequences]
        initial, actions, targets, valid = self._sequence_tensors(sequences)
        def dynamics_loss():
            return self.objectives.dynamics(self.model, initial, actions, targets, valid)
        instrumented = self.update_hook is not None
        horizon_losses = None
        if instrumented:
            with torch.no_grad():
                latent = initial
                horizon_losses = []
                for position in range(horizon):
                    latent = self.model.next(latent, actions[position], None)
                    horizon_losses.append(float((latent-targets[position]).square().mean()))
        forward_counter = ForwardCounter(self.model).start() if instrumented else None
        try:
            trace = predictor_step(self.dynamics_params, self.dynamics_optimizer, dynamics_loss,
                strategy=self.update_strategy, sam_radius=self.sam_radius,
                consistency_coef=self.config['consistency_coef'],
                clip_norm=self.config['dynamics_grad_clip'],
                synchronize_timing=instrumented)
        finally:
            if forward_counter is not None:
                forward_counter.stop()
        self.dynamics_optimizer.zero_grad(set_to_none=True)
        self.dynamics_steps += 1
        self.sampled_real_transitions += len(batch)
        self.sampled_sequence_windows += len(sequences)
        self.sampled_sequence_transitions += len(sequences) * horizon
        self.supervised_dynamics_positions += len(sequences) * horizon
        self.assert_fixed()
        metrics = dict(dynamics_loss=trace.loss, q_loss=None,
                       dynamics_gradient_norm=trace.raw_gradient_norm,
                       q_gradient_norm=None)
        if instrumented:
            self.update_hook(dict(environment_step=self.transitions,
                dynamics_optimizer_step=self.dynamics_steps, q_optimizer_step=0,
                dynamics_loss=trace.loss, dynamics_horizon_losses=horizon_losses,
                q_loss=None, q_position_losses=None,
                objective_coefficients=dict(dynamics=self.config['consistency_coef'], q=0.),
                loss_component_definition='D_multi_step_weighted_prediction; Q_frozen',
                dynamics_raw_gradient_norm=trace.raw_gradient_norm,
                dynamics_postclip_gradient_norm=trace.clipped_gradient_norm,
                dynamics_parameter_update_norm=trace.displacement_norm,
                dynamics_parameter_norm=trace.parameter_norm,
                dynamics_displacement_from_initial=float(torch.sqrt(sum(
                    (parameter-self.initial_model[name]).square().sum()
                    for name, parameter in self.model.state_dict().items()
                    if name.startswith('_dynamics.') and parameter.is_floating_point()))),
                q_raw_gradient_norm=None, q_postclip_gradient_norm=None,
                q_parameter_update_norm=None, q_parameter_norm=None,
                q_displacement_from_initial=0.,
                dynamics_learning_rate=self.dynamics_optimizer.param_groups[0]['lr'],
                q_learning_rate=None, sampled_batch_steps=list(self.last_sample_steps),
                sampled_sequence_steps=list(self.last_sequence_steps),
                valid_real_transitions=len(batch), valid_sequence_transitions=len(sequences)*horizon,
                forward_count=sum(forward_counter.counts.values()),
                forward_components=forward_counter.counts,
                forward_count_scope='top_level_component_module_calls',
                predictor_loss_closure_calls=2 if self.update_strategy == 'sam_adam' and self.sam_radius > 0 else 1,
                backward_count=2 if self.update_strategy == 'sam_adam' and self.sam_radius > 0 else 1,
                optimizer_runtime_seconds=trace.wall_time, q_optimizer_runtime_seconds=None,
                sam_radius=self.sam_radius, sam_perturbation_norm=trace.epsilon_norm,
                sam_base_loss=trace.loss, sam_perturbed_loss=trace.perturbed_loss,
                sam_raw_gradient_norm=trace.raw_gradient_norm,
                sam_gradient_norm=trace.sam_gradient_norm,
                sam_gradient_cosine=trace.raw_sam_gradient_cosine,
                sam_restoration_status=trace.restoration_status,
                diagnostic=None))
        return metrics

    @staticmethod
    def _moment_stats(optimizer):
        with torch.no_grad():
            return {name + '_l2': float(torch.sqrt(sum(
                state[name].square().sum() for state in optimizer.state.values()
                if name in state))) for name in ('exp_avg', 'exp_avg_sq')}

    def _fixed_probe(self):
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        q_training = self.model._Qs.training
        try:
            with torch.random.fork_rng(devices=devices):
                self.model.eval()
                dyn, q, _, _ = self.losses(self.fixed_probe_batch, self.fixed_probe_sequences)
                dyn_grads = torch.autograd.grad(dyn, self.dynamics_params, retain_graph=True)
                q_grads = torch.autograd.grad(q, self.q_params)
                first = self.fixed_probe_batch[0]
                with torch.no_grad():
                    observation = first['observation'].to(self.device).unsqueeze(0)
                    action = first['action'].to(self.device).unsqueeze(0)
                    prediction = self.model.next(self.model.encode(observation, None), action, None).detach().clone()
                return (float(dyn.detach()), float(q.detach()), prediction,
                        float(torch.sqrt(sum(g.square().sum() for g in dyn_grads))),
                        float(torch.sqrt(sum(g.square().sum() for g in q_grads))))
        finally:
            self.model._Qs.train(q_training)

    def parameter_audit(self):
        result = []
        groups = {'encoder': '_encoder.', 'dynamics': '_dynamics.', 'reward': '_reward.',
                  'q': '_Qs.', 'target_q': '_target_Qs_params.', 'actor': '_pi.'}
        current = self.model.state_dict()
        for name, prefix in groups.items():
            pairs = [(old, current[k]) for k, old in self.initial_model.items()
                     if k.startswith(prefix) and isinstance(old, torch.Tensor)]
            drift = sum(float((old - new).double().square().sum()) for old, new in pairs) ** .5
            result.append(dict(component=name, changed=any(not torch.equal(a, b) for a, b in pairs),
                               drift_l2=drift, elements=sum(a.numel() for a, _ in pairs)))
        self.assert_fixed()
        return result

    def state_dict(self):
        state = dict(dynamics_optimizer=self.dynamics_optimizer.state_dict(),
                             q_optimizer=self.q_optimizer.state_dict(), replay=list(self.replay),
                             update_strategy=self.update_strategy, sam_radius=self.sam_radius,
                             transitions=self.transitions, dynamics_steps=self.dynamics_steps,
                             q_steps=self.q_steps, target_steps=self.target_steps,
                             rng=self.rng.getstate(), update_seconds=self.update_seconds)
        if self.needs_sequences:
            state['objective_configuration'] = self.objective_config.as_dict()
            state['sequence_skips'] = self.sequence_skips
            state['sampling_counts'] = dict(real_transitions=self.sampled_real_transitions,
                sequence_windows=self.sampled_sequence_windows,
                sequence_transitions=self.sampled_sequence_transitions,
                dynamics_positions=self.supervised_dynamics_positions,
                critic_positions=self.supervised_critic_positions,
                total_supervised_positions=self.supervised_dynamics_positions +
                                           self.supervised_critic_positions)
        return deepcopy(state)

    def load_state_dict(self, state):
        if (state.get('update_strategy', 'adam') != self.update_strategy or
                state.get('sam_radius', 0.) != self.sam_radius):
            raise ValueError('Predictor update strategy or SAM radius mismatch')
        saved_objective = state.get('objective_configuration')
        if self.needs_sequences:
            if saved_objective != self.objective_config.as_dict():
                raise ValueError('Sequence objective configuration mismatch or missing')
        elif saved_objective is not None:
            raise ValueError('Cannot load multi-step or imagined critic adaptation state into one-step adapter')
        self.dynamics_optimizer.load_state_dict(state['dynamics_optimizer'])
        self.q_optimizer.load_state_dict(state['q_optimizer'])
        self.replay = AdaptationReplayBuffer(deepcopy(state['replay']), maxlen=self.config['capacity'])
        for key in ('transitions', 'dynamics_steps', 'q_steps', 'target_steps', 'update_seconds'):
            setattr(self, key, state[key])
        self.rng.setstate(state['rng'])
        self.sequence_skips = state.get('sequence_skips', 0) if self.needs_sequences else 0
        counts = state.get('sampling_counts', {})
        self.sampled_real_transitions = counts.get('real_transitions', 0)
        self.sampled_sequence_windows = counts.get('sequence_windows', 0)
        self.sampled_sequence_transitions = counts.get('sequence_transitions', 0)
        self.supervised_dynamics_positions = counts.get('dynamics_positions', 0)
        self.supervised_critic_positions = counts.get('critic_positions', 0)
        assert self.dynamics_steps == self.q_steps == self.target_steps
        self.assert_fixed()

    @property
    def gradient_steps(self):
        """Compatibility with the existing read-only rollout: synchronous events."""
        return self.dynamics_steps

    @property
    def update_compute_time(self):
        return self.update_seconds

    @contextmanager
    def held_out(self):
        before = deepcopy(self.model.state_dict()), self.state_dict()
        self.evaluating = True
        try:
            with torch.no_grad():
                yield
        finally:
            self.evaluating = False
            assert equal_state(before[0], self.model.state_dict()), 'Evaluation changed model'
            assert equal_state(before[1], self.state_dict()), 'Evaluation changed adaptation state'

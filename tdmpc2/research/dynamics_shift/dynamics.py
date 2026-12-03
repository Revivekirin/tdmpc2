"""Episode-boundary predictor adaptation; independent of simulator dependencies."""
from contextlib import contextmanager
from copy import deepcopy
import random
import time
import torch

from .audit import ParameterInvarianceAudit, equal_state
from .objectives import one_step_dynamics_mse
from .predictor_update import predictor_step
from .replay import AdaptationReplayBuffer
from .schedule import UpdateSchedule


class NativeBudgetReached(Exception):
    """Stop after the final native step without fabricating a terminal transition."""


class NativeBudgetMonitor:
    """Reuse the native wrapper observer; checkpoints precede episode-end updates."""
    def __init__(self, budgets, checkpoint, record=None):
        if not budgets or any(type(b) is not int or b <= 0 for b in budgets) or budgets != sorted(set(budgets)):
            raise ValueError('Native budgets must be strictly increasing positive integers.')
        self.budgets, self.checkpoint, self.record = budgets, checkpoint, record
        self.native_steps = self.decisions_started = 0
        self.index = 0

    def __call__(self, obs, record, queue_before):
        self.native_steps += 1
        self.decisions_started = int(record['policy_decision_step']) + 1
        if self.record is not None:
            self.record(record)
        if self.native_steps == self.budgets[self.index]:
            self.checkpoint(self.native_steps)
            self.index += 1
            if self.index == len(self.budgets):
                raise NativeBudgetReached()


def validate(settings):
    if settings['mode'] not in ('frozen', 'dynamics_only', 'decision_ttt'):
        raise NotImplementedError('Supported modes: frozen, dynamics_only, decision_ttt.')
    granularity = 'decision' if settings['mode'] == 'decision_ttt' else 'episode'
    if granularity == 'decision':
        if settings.get('updates_per_decision') != 1 or type(settings.get('updates_per_decision')) is not int:
            raise ValueError('updates_per_decision must be 1; this is the sole update cap.')
        if type(settings.get('update_every_decisions')) is not int or settings['update_every_decisions'] <= 0:
            raise ValueError('update_every_decisions must be a positive integer.')
    for key, expected in [('update_granularity', granularity), ('consistency_steps', 1),
                          ('action_input', 'commanded'), ('replay_source', 'fresh_shifted'),
                          ('sampling', 'uniform_without_replacement')]:
        if settings[key] != expected:
            raise NotImplementedError(f'{key} must be {expected!r} in Stage 3A.')
    for key in ('capacity', 'batch_size', 'warmup', 'updates_per_episode', 'episodes', 'eval_every'):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f'{key} must be a positive integer.')
    if settings['capacity'] < max(settings['batch_size'], settings['warmup']):
        raise ValueError('capacity must cover batch_size and warmup.')
    if not 0 < settings['lr'] < float('inf'):
        raise ValueError('lr must be finite and positive.')
    a, e = settings['adaptation_seeds'], settings['evaluation_seeds']
    if len(a) != settings['episodes'] or not e or len(set(a)) != len(a) or len(set(e)) != len(e):
        raise ValueError('Provide unique adaptation seeds for every episode and nonempty unique evaluation seeds.')
    if any(type(s) is not int or not 0 <= s < 2**32 for s in a + e) or set(a) & set(e):
        raise ValueError('Adaptation/evaluation seeds must be valid, disjoint seed sets.')
    if settings.get('native_budgets'):
        NativeBudgetMonitor(settings['native_budgets'], lambda _: None)
        if not settings.get('fixed_data_path'):
            raise ValueError('Matched-budget runs require a shared fixed_data_path.')
    fixed = settings.get('fixed_data_seeds', [])
    if (len(fixed) != len(set(fixed)) or set(fixed) & (set(a) | set(e))
            or any(type(s) is not int or not 0 <= s < 2**32 for s in fixed)):
        raise ValueError('Fixed-data seeds must be unique and separate from adaptation/evaluation seeds.')


class DynamicsAdaptation:
    def __init__(self, model, settings, consistency_coef, grad_clip_norm, seed=0,
                 *, update_strategy="adam", sam_radius=0.):
        validate(settings)
        self.model, self.settings = model, settings
        self.coef, self.clip = consistency_coef, grad_clip_norm
        if update_strategy not in ("adam", "sam_adam") or not 0 <= sam_radius < float("inf"):
            raise ValueError('Invalid predictor update strategy or SAM radius.')
        self.update_strategy, self.sam_radius = update_strategy, sam_radius
        self.replay = AdaptationReplayBuffer(maxlen=settings['capacity'])
        self.rng = random.Random(seed)
        self.schedule = UpdateSchedule(settings, 'update_every_decisions' if settings['mode'] == 'decision_ttt' else None)
        self.device = next(model.parameters()).device
        model.requires_grad_(False)
        self.params = list(model._dynamics.parameters())
        if settings['mode'] in ('dynamics_only', 'decision_ttt'):
            model._dynamics.requires_grad_(True)
            self.optimizer = torch.optim.Adam(self.params, lr=settings['lr'])
        else:
            self.optimizer = None
        model.eval()
        self.audit = ParameterInvarianceAudit(model, ('_dynamics.',), cpu_tensors=True)
        self.initial_fixed = self.audit.initial_fixed
        self.episodes = self.transitions = self.native_steps = self.gradient_steps = 0
        self.evaluating = self.in_episode = False
        self.update_compute_time = 0.
        self.initial_predictor = deepcopy(model._dynamics.state_dict())
        self.last_metrics = dict(consistency_loss=None, predictor_gradient_norm=None, predictor_update_norm=None)

    def fixed_state(self):
        return self.audit.fixed_state()

    def begin_episode(self):
        if self.evaluating or self.in_episode:
            raise RuntimeError('Invalid adaptation episode boundary.')
        self.in_episode = True
        self.episode_predictor = deepcopy(self.model._dynamics.state_dict())

    def observe(self, observation, commanded_action, next_observation, native_steps):
        if self.evaluating or not self.in_episode:
            raise RuntimeError('Replay addition requires an active adaptation episode.')
        self.replay.append(tuple(x.detach().cpu().clone() for x in
                                 (observation, commanded_action, next_observation)))
        self.transitions += 1
        self.native_steps += native_steps

    def loss(self, batch):
        obs, action, next_obs = [torch.stack(x).to(self.device) for x in zip(*batch)]
        with torch.no_grad():
            z = self.model.encode(obs, None)
            target = self.model.encode(next_obs, None)
        return one_step_dynamics_mse(self.model, z, action, target)

    def update(self):
        """Separate API for future timing policies; currently only legal between episodes."""
        if self.evaluating or self.in_episode:
            raise RuntimeError('Updates are prohibited inside episodes and held-out evaluation.')
        return self._optimizer_steps(self.settings['updates_per_episode'])

    def _optimizer_steps(self, count):
        """Shared one-step commanded-action objective and Adam implementation."""
        if self.optimizer is None or not self.schedule.ready(len(self.replay)):
            return self.last_metrics
        metrics = []
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        for _ in range(count):
            batch = self.replay.sample(self.rng, self.settings['batch_size'])
            trace = predictor_step(self.params, self.optimizer, lambda batch=batch: self.loss(batch),
                                   strategy=self.update_strategy, sam_radius=self.sam_radius,
                                   consistency_coef=self.coef, clip_norm=self.clip)
            metrics.append([trace.loss, trace.preclip_norm, trace.displacement_norm])
            self.gradient_steps += 1
        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.update_compute_time += time.perf_counter() - started
        self.last_metrics = dict(zip(self.last_metrics, torch.tensor(metrics).mean(0).tolist()))
        self.assert_fixed()
        return self.last_metrics

    def end_episode(self):
        if self.evaluating or not self.in_episode:
            raise RuntimeError('No adaptation episode to end.')
        if not equal_state(self.episode_predictor, self.model._dynamics.state_dict()):
            raise AssertionError('Predictor changed inside episode.')
        self.in_episode = False
        self.episodes += 1
        return self.update()

    def assert_fixed(self):
        self.audit.assert_fixed(self.initial_fixed, 'A frozen encoder/reward/Q/policy/target parameter changed.')
        if self.optimizer is None and not equal_state(self.initial_predictor, self.model._dynamics.state_dict()):
            raise AssertionError('Frozen predictor changed.')

    def state_dict(self):
        """Adapter state; environment/planner/global RNG are the runner's responsibility."""
        state = deepcopy(dict(version=1, settings=self.settings,
            predictor=self.model._dynamics.state_dict(),
            optimizer=self.optimizer.state_dict() if self.optimizer else None,
            replay=list(self.replay), rng=self.rng.getstate(),
            counters=(self.episodes, self.transitions, self.native_steps, self.gradient_steps),
            in_episode=self.in_episode, episode_predictor=getattr(self, 'episode_predictor', None),
            last_metrics=self.last_metrics, update_compute_time=self.update_compute_time))
        if self.update_strategy != 'adam' or self.sam_radius != 0.:
            state['predictor_update'] = dict(strategy=self.update_strategy, sam_radius=self.sam_radius)
        return state

    def load_state_dict(self, state):
        ignored = {'native_budgets', 'output', 'fixed_data_collect'}
        controls = lambda s: {k: v for k, v in s.items() if k not in ignored}
        if state['version'] != 1 or controls(state['settings']) != controls(self.settings):
            raise ValueError('Adapter resume configuration mismatch.')
        if state.get('predictor_update', dict(strategy='adam', sam_radius=0.)) != dict(
                strategy=self.update_strategy, sam_radius=self.sam_radius):
            raise ValueError('Predictor update strategy mismatch.')
        self.model._dynamics.load_state_dict(state['predictor'])
        if self.optimizer is not None:
            self.optimizer.load_state_dict(state['optimizer'])
        elif state['optimizer'] is not None:
            raise ValueError('Frozen resume contains optimizer state.')
        self.replay = AdaptationReplayBuffer(deepcopy(state['replay']), maxlen=self.settings['capacity'])
        self.rng.setstate(state['rng'])
        self.episodes, self.transitions, self.native_steps, self.gradient_steps = state['counters']
        self.in_episode = state['in_episode']
        self.episode_predictor = deepcopy(state['episode_predictor'])
        if self.episode_predictor is not None:
            self.episode_predictor = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                                      for k, v in self.episode_predictor.items()}
        self.last_metrics = deepcopy(state['last_metrics'])
        self.update_compute_time = state['update_compute_time']
        self.assert_fixed()

    @contextmanager
    def held_out(self, allow_in_episode=False):
        if self.evaluating or (self.in_episode and not allow_in_episode):
            raise RuntimeError('Evaluation requires an episode boundary.')
        model = deepcopy(self.model.state_dict())
        optimizer = deepcopy(self.optimizer.state_dict()) if self.optimizer else None
        replay = deepcopy(list(self.replay))
        counters = (self.episodes, self.transitions, self.native_steps, self.gradient_steps)
        rng = self.rng.getstate()
        in_episode = self.in_episode
        self.evaluating = True
        try:
            with torch.no_grad():
                yield
        finally:
            self.evaluating = False
            assert equal_state(model, self.model.state_dict()), 'Evaluation mutated model'
            assert equal_state(optimizer, self.optimizer.state_dict() if self.optimizer else None), 'Evaluation mutated optimizer'
            assert equal_state(replay, list(self.replay)), 'Evaluation mutated replay'
            assert counters == (self.episodes, self.transitions, self.native_steps, self.gradient_steps)
            assert rng == self.rng.getstate()
            assert self.in_episode == in_episode
            self.assert_fixed()

    def metrics(self):
        self.assert_fixed()
        return dict(adaptation_episodes=self.episodes, adaptation_transitions=self.transitions,
                    adaptation_native_steps=self.native_steps, adaptation_policy_decisions=self.transitions,
                    gradient_update_steps=self.gradient_steps, replay_size=len(self.replay),
                    replay_samples=self.gradient_steps * self.settings['batch_size'],
                    update_compute_time=self.update_compute_time,
                    parameter_drift=float(torch.sqrt(sum((v.detach()-self.initial_predictor[k].to(v.device)).square().sum()
                        for k, v in self.model._dynamics.state_dict().items() if v.is_floating_point()))),
                    reward_q_parameter_invariance=True, **self.last_metrics)

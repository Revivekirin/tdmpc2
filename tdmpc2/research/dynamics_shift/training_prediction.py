"""Read-only fixed-bank prediction monitor for an active adaptation model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .evaluation_bank import bank_index, bank_provenance, load_trajectory
from .prediction_metrics import latent_horizon_mse


class TrainingPredictionMonitor:
    def __init__(self, model, *, nominal_bank: Path, shifted_bank: Path,
                 parameter: str, severity: float, adaptation_seed: int,
                 method: str, optimizer: str, nominal_sha256: str,
                 dynamics_horizon: int, settings: dict):
        if settings.get('version') != 1 or settings.get('update_interval') != 5:
            raise ValueError('Training prediction monitor requires version 1 and five-update cadence')
        count = settings.get('monitor_trajectories_per_condition')
        stride = settings.get('start_stride')
        maximum = settings.get('max_starts_per_trajectory')
        if any(type(value) is not int or value < 1 for value in (count, stride, maximum)):
            raise ValueError('Monitor subset size and start stride must be positive integers')
        requested = settings.get('horizons')
        if requested != [1, 3, 'dynamics_horizon'] or dynamics_horizon < 1:
            raise ValueError('Expected H1, H3 and the configured dynamics horizon')
        self.horizons = sorted(set((1, 3, dynamics_horizon)))
        self.dynamics_horizon = dynamics_horizon
        self.parameter, self.severity = parameter, severity
        self.adaptation_seed = adaptation_seed
        self.method = {'dh': 'DH', 'dq1': 'DQ1', 'dqh': 'DQH'}.get(method, method) + (
            '-SAM' if optimizer == 'sam_adam' else '-Adam')
        self.comparison_group = f'{parameter}-k{severity:g}-seed{adaptation_seed}'
        self.update_interval = settings['update_interval']
        self.model = model
        self.device = next(model.parameters()).device
        initial_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        self.banks = []
        self.bank_sources = []
        for label, directory in (('nominal', nominal_bank), ('shifted', shifted_bank)):
            provenance = bank_provenance(directory)
            if provenance['expected_checkpoint_sha256'] != nominal_sha256:
                raise ValueError('Prediction bank nominal checkpoint mismatch')
            index = bank_index(directory)
            selected = [row for row in index if
                        (row['condition'].get('schedule') == 'nominal' and
                         row['condition'].get('severity') == 1. if label == 'nominal' else
                         row['condition'].get('parameter') == parameter and
                         row['condition'].get('severity') == severity and
                         row['condition'].get('schedule') == 'fixed')]
            selected.sort(key=lambda row: (row['seed'], row['file']))
            if len(selected) < count:
                raise ValueError(f'Insufficient {label} monitor trajectories')
            condition_count = len(selected)
            selected = selected[:count]
            self.bank_sources.append(dict(label=label, directory=str(directory.resolve()),
                total_bank_trajectories=len(index), monitor_trajectories=len(selected),
                matching_condition_trajectories=condition_count,
                monitor_is_subset_of_full_bank=True,
                selected=[dict(file=row['file'], sha256=row['sha256'], seed=row['seed'],
                               condition=row['condition']) for row in selected],
                index_sha256=hashlib.sha256((directory/'dataset_index.json').read_bytes()).hexdigest(),
                full_bank_evaluation='EXTERNAL_EVALUATION_ONLY'))
            for row in selected:
                trajectory = load_trajectory(directory, row)
                observations = torch.as_tensor(trajectory['observations'], dtype=torch.float32,
                                               device=self.device)
                actions = torch.as_tensor(trajectory['actions'], dtype=torch.float32,
                                          device=self.device)
                starts = list(range(0, len(actions)-max(self.horizons)+1, stride))[:maximum]
                if not starts:
                    raise ValueError('Monitor trajectory shorter than requested horizon')
                with self._read_only_model():
                    encoded = model.encode(observations, None).detach().clone()
                self.banks.append(dict(label=label, observations=observations, actions=actions,
                    encoded=encoded, starts=starts, source=trajectory))
        if any(not torch.equal(value, model.state_dict()[key])
               for key, value in initial_state.items()):
            raise AssertionError('Prediction cache preparation changed model state')

    def _read_only_model(self):
        from contextlib import contextmanager

        @contextmanager
        def context():
            modules = [(module, module.training) for module in self.model.modules()]
            devices = [self.device.index or 0] if self.device.type == 'cuda' else []
            try:
                with torch.random.fork_rng(devices=devices), torch.no_grad():
                    self.model.eval()
                    yield
            finally:
                for module, training in modules:
                    module.training = training
        return context()

    def evaluate(self, *, environment_step: int, optimizer_step: int,
                 q_optimizer_step: int, trigger: str) -> list[dict]:
        state = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        cpu_rng = torch.random.get_rng_state().clone()
        cuda_rng = (torch.cuda.get_rng_state(self.device).clone()
                    if self.device.type == 'cuda' else None)
        records = []
        with self._read_only_model():
            for bank in self.banks:
                measured = latent_horizon_mse(self.model, bank['observations'],
                    bank['actions'], bank['starts'], self.horizons,
                    encoded_observations=bank['encoded'])
                for horizon in self.horizons:
                    values = [item['latent_mse'] for item in measured
                              if item['horizon'] == horizon]
                    records.append(dict(schema_version=1, subset='monitor',
                        trigger=trigger, environment_steps=environment_step,
                        optimizer_steps=optimizer_step, q_optimizer_steps=q_optimizer_step,
                        comparison_group=self.comparison_group, method=self.method,
                        shift_parameter=self.parameter, shift_value=self.severity,
                        adaptation_seed=self.adaptation_seed, adaptation_seed_count=1,
                        dynamics_horizon=self.dynamics_horizon,
                        bank_condition=json.dumps(bank['source']['condition'], sort_keys=True),
                        bank_seed=bank['source']['seed'],
                        bank_sha256=bank['source']['bank_sha256'],
                        bank_label=bank['label'], horizon=horizon,
                        start_count=len(values), mean_latent_mse=sum(values)/len(values)))
        if any(not torch.equal(value, self.model.state_dict()[key]) for key, value in state.items()):
            raise AssertionError('Training prediction monitor changed model state')
        if not torch.equal(cpu_rng, torch.random.get_rng_state()) or (
                cuda_rng is not None and not torch.equal(cuda_rng, torch.cuda.get_rng_state(self.device))):
            raise AssertionError('Training prediction monitor changed RNG state')
        return records

"""Optional, versioned recording and snapshot schedule for new NS-Gym runs."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess


UPDATE_FIELDS = (
    'environment_step', 'dynamics_optimizer_step', 'q_optimizer_step',
    'dynamics_loss', 'dynamics_horizon_losses', 'q_loss', 'q_position_losses',
    'objective_coefficients', 'loss_component_definition',
    'dynamics_raw_gradient_norm',
    'dynamics_postclip_gradient_norm', 'dynamics_parameter_update_norm',
    'dynamics_parameter_norm', 'dynamics_displacement_from_initial',
    'q_raw_gradient_norm', 'q_postclip_gradient_norm', 'q_parameter_update_norm',
    'q_parameter_norm', 'q_displacement_from_initial', 'dynamics_learning_rate',
    'q_learning_rate', 'sampled_batch_steps', 'sampled_sequence_steps',
    'valid_real_transitions', 'valid_sequence_transitions', 'forward_count',
    'forward_components', 'forward_count_scope', 'predictor_loss_closure_calls',
    'backward_count', 'optimizer_runtime_seconds', 'q_optimizer_runtime_seconds',
    'sam_radius', 'sam_perturbation_norm', 'sam_base_loss', 'sam_perturbed_loss',
    'sam_raw_gradient_norm', 'sam_gradient_norm', 'sam_gradient_cosine',
    'sam_restoration_status', 'diagnostic', 'adaptation_seed',
    'physical_condition', 'model_version',
)


def normalize_update_record(record: dict) -> dict:
    unknown = set(record) - set(UPDATE_FIELDS)
    if unknown:
        raise ValueError(f'Unknown optimizer log fields: {sorted(unknown)}')
    return {'schema_version': 1, **{key: record.get(key) for key in UPDATE_FIELDS}}


class ForwardCounter:
    """Count actual top-level component invocations during one optimizer event."""

    def __init__(self, model):
        self.model = model
        self.counts = {}
        self.handles = []

    def start(self):
        for name in ('_encoder', '_dynamics', '_Qs', '_target_Qs_params'):
            component = getattr(self.model, name, None)
            if component is None:
                continue
            members = list(component.children()) if component.__class__.__name__ in ('ModuleList', 'ModuleDict') else [component]
            for member in members:
                def count(_module, _inputs, _output, *, component_name=name):
                    self.counts[component_name] = self.counts.get(component_name, 0) + 1
                self.handles.append(member.register_forward_hook(count))
        return self

    def stop(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class TrainingProtocol:
    def __init__(self, settings: dict):
        if settings.get("version") != 1:
            raise ValueError("Unsupported training protocol version")
        self.settings = settings
        self.initial_update_interval = self._positive("initial_update_interval")
        self.initial_update_limit = self._positive("initial_update_limit")
        self.later_update_interval = self._positive("later_update_interval")
        self.diagnostic_interval = self._positive("diagnostic_interval")
        milestones = settings.get("environment_milestones")
        if not isinstance(milestones, list) or not milestones or milestones[0] != 0 or \
                milestones != sorted(set(milestones)) or any(type(v) is not int or v < 0 for v in milestones):
            raise ValueError("Environment milestones must be sorted unique nonnegative integers starting at 0")
        self.environment_milestones = tuple(milestones)

    def _positive(self, key: str) -> int:
        value = self.settings.get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        return value

    @classmethod
    def load(cls, path: Path) -> "TrainingProtocol":
        return cls(json.loads(path.read_text()))

    def update_snapshot_due(self, optimizer_step: int) -> bool:
        if type(optimizer_step) is not int or optimizer_step < 1:
            return False
        if optimizer_step <= self.initial_update_limit:
            return optimizer_step % self.initial_update_interval == 0
        return (optimizer_step - self.initial_update_limit) % self.later_update_interval == 0

    def environment_snapshot_due(self, environment_step: int, budget: int) -> bool:
        return environment_step <= budget and environment_step in self.environment_milestones

    def diagnostic_due(self, optimizer_step: int) -> bool:
        return optimizer_step > 0 and optimizer_step % self.diagnostic_interval == 0


def require_clean_revision(root: Path) -> str:
    """Keep an opt-in protocol run bound to one committed source revision."""
    dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True)
    if dirty:
        raise RuntimeError('Common training protocol requires a clean, committed checkout')
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()


def model_snapshot(path: Path, *, model, identity: dict, environment_step: int,
                   dynamics_step: int, q_step: int, parent_sha256: str,
                   protocol: TrainingProtocol) -> int:
    """Save evaluation weights only; full runner snapshots remain the resume source."""
    import torch

    payload = dict(schema_version=1, identity=identity,
                   model={key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()},
                   transitions=environment_step,
                   predictor_optimizer_steps=dynamics_step,
                   critic_optimizer_steps=q_step,
                   checkpoint_sha256=parent_sha256,
                   training_protocol=protocol.settings,
                   resume="evaluation_only_use_full_snapshot_for_adapter_state")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    torch.save(payload, path)
    return path.stat().st_size

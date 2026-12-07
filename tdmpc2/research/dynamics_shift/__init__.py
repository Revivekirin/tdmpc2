"""Dynamics shift adaptation and checkpoint inspection.

Submodules load on demand so static checkpoint inspection needs no torch.
"""

from importlib import import_module

_EXPORTS = {
    "AdaptationBinding": "factory",
    "compose_adaptation": "factory",
    "AdaptationConfig": "interfaces",
    "AdaptationState": "interfaces",
    "AdaptationStrategy": "interfaces",
    "Method": "interfaces",
    "AdaptationReplayBuffer": "replay",
    "UpdateSchedule": "schedule",
    "ParameterInvarianceAudit": "audit",
    "DynamicsAdaptation": "dynamics",
    "DecisionAdapter": "decision",
    "DynamicsCriticAdaptation": "dynamics_critic",
    "AdaptationRunner": "runner",
    "TransitionEvent": "runner",
    "JointAdaptation": "joint",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value

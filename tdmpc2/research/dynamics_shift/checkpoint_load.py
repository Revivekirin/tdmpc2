"""Strict state-dict compatibility and frozen-component checks."""

from __future__ import annotations

from typing import Any

import torch


def model_state(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    model = payload.get("model")
    if not isinstance(model, dict) or not model:
        raise ValueError("Checkpoint has no model state dict")
    if any(not isinstance(key, str) or not isinstance(tensor, torch.Tensor)
           for key, tensor in model.items()):
        raise ValueError("Model state dict contains a non-tensor entry")
    return model


def resolved_model_state(payload: dict[str, Any],
                         reference: dict[str, torch.Tensor] | None = None
                         ) -> dict[str, torch.Tensor]:
    """Use full model payloads or strictly overlay a dynamics-only predictor."""
    if isinstance(payload.get("model"), dict):
        return model_state(payload)
    adapter = payload.get("adapter")
    predictor = adapter.get("predictor") if isinstance(adapter, dict) else None
    if not isinstance(predictor, dict):
        raise ValueError("Snapshot has neither full model nor predictor state")
    if reference is None:
        raise ValueError("Adapter-only snapshot requires a nominal model")
    expected = {key.removeprefix("_dynamics.") for key in reference
                if key.startswith("_dynamics.")}
    if set(predictor) != expected or any(not isinstance(value, torch.Tensor)
                                         for value in predictor.values()):
        raise ValueError("Predictor keys differ from nominal dynamics module")
    result = dict(reference)
    for key, value in predictor.items():
        result["_dynamics." + key] = value
    return result


def compare_model_states(reference: dict[str, torch.Tensor],
                         adapted: dict[str, torch.Tensor],
                         mutable_prefixes: tuple[str, ...] = ()
                         ) -> dict[str, Any]:
    missing = sorted(reference.keys() - adapted.keys())
    unexpected = sorted(adapted.keys() - reference.keys())
    incompatible = sorted(key for key in reference.keys() & adapted.keys()
                          if reference[key].shape != adapted[key].shape or
                          reference[key].dtype != adapted[key].dtype)
    frozen_changed = sorted(key for key in reference.keys() & adapted.keys()
                            if key not in incompatible and
                            not key.startswith(mutable_prefixes) and
                            not torch.equal(reference[key].cpu(), adapted[key].cpu()))
    return dict(compatible=not (missing or unexpected or incompatible),
                frozen_unchanged=not frozen_changed,
                missing_keys=missing, unexpected_keys=unexpected,
                incompatible_tensors=incompatible, frozen_changed=frozen_changed)


def mutable_prefixes(method: str | None) -> tuple[str, ...] | None:
    if method is None:
        return None
    if method == "nominal":
        return ()
    if method.startswith("dynamics_only_"):
        return ("_dynamics.",)
    if method.startswith("dynamics_q") or method == "dynamics_q":
        return ("_dynamics.", "_Qs.", "_target_Qs_params.", "_detach_Qs_params.")
    if method.startswith("full_joint"):
        return None
    return None

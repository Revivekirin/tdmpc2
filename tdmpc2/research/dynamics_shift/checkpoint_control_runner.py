"""CUDA NS-Gym control evaluation of audited, trusted model snapshots."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

from .control_evaluation import evaluate_episode


def _state_digest(state: dict[str, Any]) -> str:
    import torch
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("Model state contains a non-tensor")
        digest.update(key.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_agent(checkpoint: Path, nominal_checkpoint: Path):
    """Strictly construct the original model from the saved nominal configuration."""
    import torch
    from omegaconf import OmegaConf
    from common.parser import cfg_to_dataclass
    from tdmpc2 import TDMPC2
    from .checkpoint_load import resolved_model_state

    if not torch.cuda.is_available():
        raise RuntimeError("Original TD-MPC2 requires CUDA")
    metadata = json.loads((nominal_checkpoint / "metadata.json").read_text())
    cfg = cfg_to_dataclass(OmegaConf.create(metadata["config"]))
    cfg.compile = False
    agent = TDMPC2(cfg)
    reference_payload = torch.load(nominal_checkpoint / "model.pt",
                                   map_location="cpu", weights_only=True)
    reference_state = resolved_model_state(reference_payload)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload is not a mapping")
    agent.model.load_state_dict(resolved_model_state(payload, reference_state), strict=True)
    scale_file = nominal_checkpoint / "optimizers.pt"
    scale = torch.load(scale_file, map_location="cpu", weights_only=True)["scale"]
    agent.scale.load_state_dict(scale)
    if "scale" in payload:
        agent.scale.load_state_dict(payload["scale"])
    agent.model.eval()
    for parameter in agent.model.parameters():
        parameter.requires_grad_(False)
    return agent


def control_job(job: dict[str, Any], nominal_checkpoint: Path,
                *, horizon: int, discount: float, deterministic: bool
                ) -> dict[str, Any]:
    import numpy as np
    import torch
    from envs.nsgym.halfcheetah import HalfCheetah
    from envs.nsgym.severity import SeverityHalfCheetah

    condition = job["environment"]
    if condition.get("task") != "nsgym-halfcheetah":
        raise NotImplementedError("Only HalfCheetah control conditions are implemented")
    seed = job["evaluation_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    agent = load_agent(Path(job["checkpoint_path"]), nominal_checkpoint)
    before = _state_digest(agent.model.state_dict())
    if condition["mode"] == "nominal":
        env = HalfCheetah(mode="nominal", seed=seed, max_episode_steps=horizon)
    elif condition["mode"] == "fixed":
        env = SeverityHalfCheetah(parameter=condition["parameter"],
                                  severity=float(condition["severity"]), schedule="fixed",
                                  seed=seed, max_episode_steps=horizon)
    else:
        raise NotImplementedError("Only nominal and fixed physical conditions are implemented")
    try:
        agent._prev_mean.zero_()
        with torch.no_grad():
            result = evaluate_episode(
                agent, env, seed=seed, horizon=horizon, discount=discount,
                deterministic=deterministic,
                observation_adapter=lambda observation: torch.as_tensor(
                    observation, dtype=torch.float32))
        if _state_digest(agent.model.state_dict()) != before:
            raise AssertionError("Model changed during held-out control evaluation")
        if hasattr(env, "readback"):
            result["physical_parameter_actual"] = env.readback()
            result["physical_parameter_nominal"] = env.nominal_value
        return dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                    evaluation_environment=condition, **result)
    finally:
        env.close()


def prediction_job(job: dict[str, Any], nominal_checkpoint: Path,
                   *, horizons: list[int], start_stride: int) -> dict[str, Any]:
    """Measure fixed-bank errors without interacting with the environment."""
    import torch
    from .evaluation_bank import load_trajectory
    from .prediction_metrics import latent_horizon_mse

    if type(start_stride) is not int or start_stride < 1:
        raise ValueError("start_stride must be positive")
    bank = load_trajectory(Path(job["bank_dir"]), dict(
        file=job["bank_file"], sha256=job["bank_sha256"],
        seed=job["evaluation_seed"], condition=job["environment"]))
    agent = load_agent(Path(job["checkpoint_path"]), nominal_checkpoint)
    before = _state_digest(agent.model.state_dict())
    observations = torch.as_tensor(bank["observations"], dtype=torch.float32, device=agent.device)
    actions = torch.as_tensor(bank["actions"], dtype=torch.float32, device=agent.device)
    max_horizon = max(horizons)
    starts = list(range(0, len(actions) - max_horizon + 1, start_stride))
    metrics = latent_horizon_mse(agent.model, observations, actions, starts, horizons)
    if _state_digest(agent.model.state_dict()) != before:
        raise AssertionError("Model changed during fixed-bank prediction evaluation")
    return dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                bank_sha256=bank["bank_sha256"], bank_seed=bank["seed"],
                bank_condition=bank["condition"], metrics=metrics)

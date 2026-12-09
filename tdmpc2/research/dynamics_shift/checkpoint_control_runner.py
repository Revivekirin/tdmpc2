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


def prediction_jobs_batched(jobs: list[dict[str, Any]], nominal_checkpoint: Path, *,
                            horizons: list[int], start_stride: int) -> list[dict[str, Any]]:
    """Load one checkpoint once and preserve each bank trajectory's raw identity."""
    import torch
    from .evaluation_bank import load_trajectory
    from .prediction_metrics import latent_horizon_mse_batched

    if not jobs or type(start_stride) is not int or start_stride < 1:
        raise ValueError("Provide prediction jobs and a positive stride")
    reference = jobs[0]
    identity = (reference["checkpoint_path"], reference["checkpoint_id"],
                reference["environment"], reference["bank_dir"])
    if any(job["metric"] != "prediction" or
           (job["checkpoint_path"], job["checkpoint_id"], job["environment"],
            job["bank_dir"]) != identity for job in jobs):
        raise ValueError("A prediction batch must share one checkpoint and bank condition")
    banks = [load_trajectory(Path(job["bank_dir"]), dict(
        file=job["bank_file"], sha256=job["bank_sha256"],
        seed=job["evaluation_seed"], condition=job["environment"])) for job in jobs]
    agent = load_agent(Path(reference["checkpoint_path"]), nominal_checkpoint)
    before = _state_digest(agent.model.state_dict())
    trajectories = [(torch.as_tensor(bank["observations"], dtype=torch.float32, device=agent.device),
                     torch.as_tensor(bank["actions"], dtype=torch.float32, device=agent.device))
                    for bank in banks]
    metrics = latent_horizon_mse_batched(agent.model, trajectories,
                                          start_stride=start_stride, horizons=horizons)
    if _state_digest(agent.model.state_dict()) != before:
        raise AssertionError("Model changed during batched fixed-bank prediction evaluation")
    return [dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                 bank_sha256=bank["bank_sha256"], bank_seed=bank["seed"],
                 bank_condition=bank["condition"], metrics=rows)
            for job, bank, rows in zip(jobs, banks, metrics)]


def error_propagation_job(job: dict[str, Any], nominal_checkpoint: Path, *,
                          start_stride: int, jacobian_iterations: int) -> dict[str, Any]:
    """Compare autoregressive and teacher-forced dynamics on one fixed trajectory."""
    import time
    import torch
    from .error_propagation import (HORIZONS, propagation_rows,
                                    sampled_jacobian_spectral_norm)
    from .evaluation_bank import load_trajectory

    started = time.perf_counter()
    bank = load_trajectory(Path(job["bank_dir"]), dict(
        file=job["bank_file"], sha256=job["bank_sha256"],
        seed=job["bank_seed"], condition=job["bank_condition"]))
    agent = load_agent(Path(job["checkpoint_path"]), nominal_checkpoint)
    before = _state_digest(agent.model.state_dict())
    observations = torch.as_tensor(bank["observations"], dtype=torch.float32,
                                   device=agent.device)
    actions = torch.as_tensor(bank["actions"], dtype=torch.float32, device=agent.device)
    starts = list(range(0, len(actions) - max(HORIZONS) + 1, start_stride))
    if not starts:
        raise ValueError("Fixed bank is shorter than the maximum prediction horizon")
    with torch.no_grad():
        true_latents = torch.cat([
            agent.model.encode(observations[index:index + 256], None)
            for index in range(0, len(observations), 256)]).detach()
    rows = propagation_rows(agent.model, true_latents, actions, starts,
                            max_horizon=max(HORIZONS))
    jacobian = [dict(start=start, sampled_jacobian_spectral_norm=
                     sampled_jacobian_spectral_norm(
                         agent.model, true_latents[start:start + 1],
                         actions[start:start + 1], iterations=jacobian_iterations,
                         seed=job["bank_seed"] + start))
                for start in starts]
    sampled_k = max(row["sampled_jacobian_spectral_norm"] for row in jacobian)
    for row in rows:
        slack = (row["teacher_forced_l2"] + sampled_k * row["previous_error_l2"]
                 - row["rollout_error_l2"])
        row["sampled_k_bound_slack"] = slack
        row["sampled_k_bound_violated"] = slack < -1e-5
    if _state_digest(agent.model.state_dict()) != before:
        raise AssertionError("Model changed during propagation evaluation")
    return dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                bank_sha256=bank["bank_sha256"], bank_seed=bank["seed"],
                bank_condition=bank["condition"], horizons=list(HORIZONS),
                start_stride=start_stride, jacobian_iterations=jacobian_iterations,
                sampled_jacobian_is_global_bound=False, sampled_k_max=sampled_k,
                rows=rows, jacobian=jacobian,
                duration_seconds=time.perf_counter() - started)


def geometry_job(job: dict[str, Any], nominal_checkpoint: Path, *,
                 radii: list[float], directions: int,
                 lanczos_iterations: int) -> dict[str, Any]:
    """Evaluate fixed-bank H1 dynamics geometry without optimizer updates."""
    import time
    import torch
    from .checkpoint_load import resolved_model_state
    from .evaluation_bank import load_trajectory
    from .geometry_metrics import (flat, first_order_sharpness, gradient,
                                   lanczos_extremes, zeroth_order_sharpness)

    started = time.perf_counter()
    bank = load_trajectory(Path(job["bank_dir"]), dict(
        file=job["bank_file"], sha256=job["bank_sha256"],
        seed=job["evaluation_seed"], condition=job["environment"]))
    agent = load_agent(Path(job["checkpoint_path"]), nominal_checkpoint)
    before = _state_digest(agent.model.state_dict())
    parameters = list(agent.model._dynamics.parameters())
    for parameter in parameters:
        parameter.requires_grad_(True)
    observations = torch.as_tensor(bank["observations"], dtype=torch.float32,
                                   device=agent.device)
    actions = torch.as_tensor(bank["actions"], dtype=torch.float32, device=agent.device)
    starts = list(range(0, len(actions), max(1, len(actions) // 10)))[:10]
    if not starts:
        raise ValueError("Geometry bank has no transitions")
    with torch.no_grad():
        targets = [(agent.model.encode(observations[s:s + 1], None).detach(),
                    agent.model.encode(observations[s + 1:s + 2], None).detach())
                   for s in starts]

    def loss():
        return torch.stack([
            (agent.model.next(start, actions[s:s + 1], None) - target).square().mean()
            for s, (start, target) in zip(starts, targets)]).mean()

    reference = resolved_model_state(torch.load(nominal_checkpoint / "model.pt",
                                               map_location="cpu", weights_only=True))
    nominal = flat(reference["_dynamics." + name].to(agent.device)
                   for name, _ in agent.model._dynamics.named_parameters())
    current = flat(parameter.detach() for parameter in parameters)
    with torch.enable_grad():
        base_loss = float(loss().detach())
        gradient_norm = float(gradient(loss, parameters).norm())
        eigen = lanczos_extremes(loss, parameters, iterations=lanczos_iterations,
                                 seed=job["evaluation_seed"])
        metrics = []
        for radius in radii:
            zero = zeroth_order_sharpness(loss, parameters, radius,
                                          directions=directions, seed=job["evaluation_seed"])
            first = first_order_sharpness(loss, parameters, radius,
                                          directions=directions, seed=job["evaluation_seed"])
            metrics.append(dict(radius=radius, base_prediction_loss=base_loss,
                                gradient_l2=gradient_norm,
                                parameter_l2=float(current.norm()),
                                displacement_from_nominal_l2=float((current - nominal).norm()),
                                zeroth_order_sharpness_estimate=zero["max_loss_increase"],
                                first_order_sharpness_estimate=first["max_gradient_norm_squared"],
                                baseline_gradient_norm_squared=first["baseline_gradient_norm_squared"],
                                max_positive_hessian_eigenvalue=eigen["maximum_positive_eigenvalue"],
                                minimum_hessian_eigenvalue=eigen["minimum_eigenvalue"],
                                largest_magnitude_hessian_eigenvalue=eigen["largest_magnitude_eigenvalue"],
                                max_eigen_residual_estimate=eigen["maximum_residual_estimate"],
                                min_eigen_residual_estimate=eigen["minimum_residual_estimate"],
                                lanczos_iterations=eigen["iterations"],
                                search_directions=directions, bank_transitions=len(starts)))
    if _state_digest(agent.model.state_dict()) != before:
        raise AssertionError("Model changed during geometry evaluation")
    return dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                bank_sha256=bank["bank_sha256"], bank_seed=bank["seed"],
                bank_condition=bank["condition"], parameter_scope="_dynamics",
                loss="fixed_bank_h1_latent_mse", restoration_status="PASS",
                duration_seconds=time.perf_counter() - started, metrics=metrics)

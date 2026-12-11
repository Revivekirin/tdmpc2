"""Shared, read-only checkpoint/bank preparation for runtime diagnostics."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import tempfile

from ..audit import ROOT
from ..collect_trajectory_bank import digest


def verified_trajectory(checkpoint, bank, *, nominal_only=False):
    import numpy as np
    sys.path.insert(0, str(ROOT / "tdmpc2"))
    from research.dynamics_shift.evaluation_bank import bank_index, bank_provenance, load_trajectory

    checkpoint, bank = Path(checkpoint).resolve(strict=True), Path(bank).resolve(strict=True)
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    model_hash = digest(checkpoint / "model.pt")
    if metadata.get("model_sha256") != model_hash:
        raise ValueError("Checkpoint hash differs from metadata")
    if bank_provenance(bank)["expected_checkpoint_sha256"] != model_hash:
        raise ValueError("Bank/checkpoint provenance mismatch")
    records = bank_index(bank)
    if nominal_only:
        records = [r for r in records if r["condition"].get("schedule") == "nominal"]
        if len(records) != 1:
            raise ValueError("Expected exactly one nominal trajectory")
    if not records:
        raise ValueError("Empty trajectory bank")
    record = records[0]
    trajectory = load_trajectory(bank, record)
    with np.load(bank / record["file"], allow_pickle=False) as source:
        rewards = source["rewards"].copy()
        terminated = source["terminated"].copy()
        truncated = source["truncated"].copy()
    observations, actions = trajectory["observations"], trajectory["actions"]
    if any(len(values) != len(actions) for values in (rewards, terminated, truncated)):
        raise ValueError("Trajectory reward/terminal indexing mismatch")
    manifest = json.loads((bank / "manifest.json").read_text())
    return dict(checkpoint=checkpoint, bank=bank, model_hash=model_hash,
                record=record, observations=observations, actions=actions,
                rewards=rewards, terminated=terminated, truncated=truncated,
                horizon=int(manifest["horizon"]), seed=int(record["seed"]))


def load_frozen_agent(checkpoint):
    import torch
    sys.path.insert(0, str(ROOT / "tdmpc2"))
    from research.dynamics_shift.checkpoint_control_runner import load_agent

    if not torch.cuda.is_available():
        raise RuntimeError("Original TD-MPC2 checkpoint requires CUDA")
    agent = load_agent(Path(checkpoint) / "model.pt", Path(checkpoint))
    agent.model.eval()
    return agent


def make_environment(condition, seed, horizon):
    sys.path.insert(0, str(ROOT / "tdmpc2"))
    from envs.nsgym.halfcheetah import HalfCheetah
    from envs.nsgym.severity import SeverityHalfCheetah

    if condition["schedule"] == "nominal":
        return HalfCheetah(mode="nominal", seed=seed, max_episode_steps=horizon)
    if condition["schedule"] == "fixed":
        return SeverityHalfCheetah(parameter=condition["parameter"],
            severity=float(condition["severity"]), schedule="fixed", seed=seed,
            max_episode_steps=horizon)
    raise ValueError("Unsupported bank condition for replay")


def replay_planner_prefix(agent, source, observations, actions, *, seed, step, companions=()):
    """Recreate the frozen planner and physical state from an indexed prefix."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    agent._prev_mean.zero_()
    for i in range(step):
        planned = agent.act(torch.as_tensor(observations[i], dtype=torch.float32),
                            t0=i == 0, eval_mode=True).detach().cpu().numpy()
        if not np.array_equal(np.asarray(planned, dtype=np.float32), actions[i]):
            raise AssertionError(f"Frozen planner replay mismatch at {i}")
        source.step(actions[i])
        for environment in companions:
            environment.step(np.zeros_like(actions[i]))


def write_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".partial-",
                                     suffix=".json", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)

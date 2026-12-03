"""Deterministic fixed replay for bounded predictor update comparisons."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from .checkpoints import file_sha256


MILESTONES = (0, 1, 5, 10, 25, 50)
RADII = (1e-5, 1e-4, 1e-3)  # raw Euclidean parameter norm; fixed before evaluation


def minibatch_tape(length=3000, *, steps=50, batch_size=64, seed=42000001):
    if length < batch_size or steps < 1 or batch_size < 1:
        raise ValueError("Invalid replay/tape dimensions")
    rng = random.Random(seed)
    tape = np.asarray([rng.sample(range(length), batch_size) for _ in range(steps)], dtype="<i4")
    if any(len(set(row)) != batch_size for row in tape):
        raise AssertionError("Sampling must be without replacement within a batch")
    return tape, hashlib.sha256(tape.tobytes()).hexdigest()


def load_fixed_stream(run: Path, *, expected_checkpoint_sha256: str):
    """Validate the existing frozen 3-episode, damping×2 stream before training."""
    manifest = json.loads((run / "manifest.json").read_text())
    identity = manifest["identity"]
    if identity != dict(parameter="bthigh_damping", severity=2.0, method="frozen",
                        schedule="fixed", adaptation_seed=42000001, synthetic=False):
        raise ValueError("Fixed stream identity differs")
    if manifest.get("checkpoint", {}).get("model_sha256") != expected_checkpoint_sha256:
        # Historical manifests use a nested selection entry; require one of its
        # explicitly recorded parent hashes instead of trusting the directory name.
        candidates = [manifest.get("checkpoint_sha256"), manifest.get("expected_checkpoint_sha256")]
        candidates += [manifest.get(k, {}).get("model_sha256") for k in ("checkpoint", "selection")]
        if expected_checkpoint_sha256 not in candidates:
            raise ValueError("Fixed stream checkpoint parent differs")
    observations, actions, hashes = [], [], []
    for episode in range(3):
        path = run / f"online-{episode:03d}.npz"
        hashes.append(file_sha256(path))
        with np.load(path, allow_pickle=False) as source:
            obs = np.asarray(source["observations"], dtype=np.float32)
            act = np.asarray(source["actions"], dtype=np.float32)
        if obs.shape != (1001, 17) or act.shape != (1000, 6) or not (
                np.isfinite(obs).all() and np.isfinite(act).all()):
            raise ValueError(f"Invalid frozen episode: {path}")
        observations.append(obs[:-1]); actions.append(act)
    next_observations = []
    for episode in range(3):
        with np.load(run / f"online-{episode:03d}.npz", allow_pickle=False) as source:
            next_observations.append(np.asarray(source["observations"][1:], dtype=np.float32))
    return (np.concatenate(observations), np.concatenate(actions),
            np.concatenate(next_observations)), hashes


def validate_bank_partition(train_hashes, development, evaluation):
    """Require distinct hashes and calibration/evaluation seed namespaces."""
    hashes = list(train_hashes) + [x[2] for x in development + evaluation]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate train/development/evaluation bank")
    if any(not 41000000 <= seed < 42000000 for seed, _, _ in development):
        raise ValueError("Development must use physical calibration seeds")
    if any(not 43000000 <= seed < 44000000 for seed, _, _ in evaluation):
        raise ValueError("Final evaluation must use held-out seeds")
    if set(x[0] for x in development) & set(x[0] for x in evaluation):
        raise ValueError("Development and evaluation seeds overlap")


def select_radius(development_losses, radii=RADII):
    """Select by shifted development H1 at step 50; deterministic tie break."""
    if set(development_losses) != set(radii) or any(not np.isfinite(v) for v in development_losses.values()):
        raise ValueError("All prespecified radii need finite development results")
    return min(radii, key=lambda radius: (development_losses[radius], radius))

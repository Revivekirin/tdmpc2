"""Deterministic fixed replay for bounded predictor update comparisons."""
from __future__ import annotations

import hashlib
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from .checkpoints import file_sha256


MILESTONES = (0, 1, 5, 10, 25, 50)
RADII = (1e-5, 1e-4, 1e-3)  # raw Euclidean parameter norm; fixed before evaluation
ADDITIONAL_RADII = (0.01, 0.03, 0.1, 0.3)
MAX_DEVELOPMENT_DEGRADATION = 0.05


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


def load_reference_trajectory(root: Path):
    """Verify and read the completed original-radius fixed-replay run."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    arms = ("adam",) + tuple(f"sam_{r:g}" for r in RADII)
    if manifest.get("status") != "PASS" or manifest.get("radii") != list(RADII) or \
            manifest.get("tape_sha256") is None:
        raise ValueError("Reference trajectory is not a completed original-radius run")
    tape_path = root / "minibatch_tape.npy"
    tape = np.load(tape_path, allow_pickle=False)
    if tape.shape != (50, 64) or tape.dtype != np.dtype("<i4") or \
            file_sha256(tape_path) != manifest["tape_file_sha256"] or \
            hashlib.sha256(tape.tobytes()).hexdigest() != manifest["tape_sha256"] or \
            any(len(set(row.tolist())) != 64 for row in tape):
        raise ValueError("Reference minibatch tape differs")
    with (root / "updates.csv").open(newline="") as stream:
        updates = list(csv.DictReader(stream))
    with (root / "milestones.csv").open(newline="") as stream:
        milestones = list(csv.DictReader(stream))
    if len(updates) != 200 or len(milestones) != 24:
        raise ValueError("Reference trajectory row count differs")
    for arm in arms:
        rows = [x for x in updates if x["arm"] == arm]
        points = [x for x in milestones if x["arm"] == arm]
        if [int(x["step"]) for x in rows] != list(range(1, 51)) or \
                [int(x["step"]) for x in points] != list(MILESTONES) or \
                any(int(x["optimizer_steps"]) != int(x["step"]) for x in rows):
            raise ValueError(f"Reference arm incomplete: {arm}")
        for step in MILESTONES:
            if not (root / f"snapshot-{arm}-{step:02d}.pt").is_file():
                raise ValueError(f"Reference snapshot missing: {arm} {step}")
    return manifest, tape, updates, milestones


def load_predictor_snapshot(root: Path, arm: str, step: int):
    data = torch.load(Path(root) / f"snapshot-{arm}-{step:02d}.pt",
                      map_location="cpu", weights_only=False)
    if data["arm"] != arm or data["step"] != step:
        raise ValueError("Snapshot identity differs")
    return data


def predictor_vector(saved):
    values = list(saved["predictor"].values())
    if not values or any(not torch.is_tensor(v) or not v.is_floating_point() for v in values):
        raise ValueError("Unexpected predictor state")
    return torch.cat([v.detach().reshape(-1).to(torch.float64) for v in values])


def first_adam_gradient_from_state(saved):
    """Recover the first optimizer gradient from a fresh Adam first moment."""
    group = saved["optimizer"]["param_groups"]
    if len(group) != 1 or group[0]["weight_decay"] != 0 or group[0]["amsgrad"]:
        raise ValueError("Expected the original fresh Adam parameter group")
    beta1, beta2 = group[0]["betas"]
    ids = group[0]["params"]
    states = saved["optimizer"]["state"]
    shapes = [value.shape for value in saved["predictor"].values()]
    if len(ids) != len(shapes) or set(states) != set(ids):
        raise ValueError("Optimizer/predictor parameter identity differs")
    pieces = []
    for key, shape in zip(ids, shapes):
        state = states[key]
        if int(state["step"]) != 1 or state["exp_avg"].shape != shape:
            raise ValueError("Expected a one-step Adam moment with matching shape")
        g = state["exp_avg"].detach().to(torch.float64) / (1 - beta1)
        v = state["exp_avg_sq"].detach().to(torch.float64) / (1 - beta2)
        if not torch.allclose(v, g.square(), rtol=3e-5, atol=1e-15):
            raise ValueError("First Adam moment does not reconstruct the second moment")
        pieces.append(g.reshape(-1))
    return torch.cat(pieces)


def vector_cosine(a, b):
    denominator = a.norm() * b.norm()
    return max(-1., min(1., float(torch.dot(a, b) / denominator))) if denominator else None


def development_stop_reason(shifted_h1, nominal_h1, adam_shifted_h1, adam_nominal_h1,
                            *, threshold=MAX_DEVELOPMENT_DEGRADATION):
    """Stop considering larger radii after development loss degradation."""
    values = (shifted_h1, nominal_h1, adam_shifted_h1, adam_nominal_h1)
    if not all(np.isfinite(x) and x > 0 for x in values):
        return "nonfinite_or_nonpositive_development_loss"
    if shifted_h1 > adam_shifted_h1 * (1 + threshold):
        return "shifted_development_h1_degraded"
    if nominal_h1 > adam_nominal_h1 * (1 + threshold):
        return "nominal_development_h1_degraded"
    return None

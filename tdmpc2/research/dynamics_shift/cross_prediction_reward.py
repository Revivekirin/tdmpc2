"""Read-only matched prediction and immediate-reward evaluation on frozen banks."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .checkpoint_load import resolved_model_state


FAMILIES = ("bthigh_damping", "torso_mass")
SEVERITIES = (1.0, 1.25, 1.5, 2.0)
METHODS = ("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
ADAPTATION_SEEDS = (42000001, 42000002, 42000003)
EVALUATION_SEEDS = tuple(range(43000001, 43000021))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_source(path: str | Path, root: Path) -> Path:
    """Map recorded server result paths into this checkout without changing identity."""
    parts = Path(path).parts
    for i in range(len(parts) - 1):
        if parts[i:i + 2] == ("results", "nsgym"):
            return root.joinpath(*parts[i:])
    raise ValueError(f"Not an nsgym result path: {path}")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit_inputs(root: Path, cross_root: Path, bank_dir: Path,
                 nominal_checkpoint: Path) -> tuple[list[dict], list[dict], dict]:
    """Verify the complete 24-checkpoint / 160-bank identity and reward alignment."""
    from .evaluation_bank import bank_index, bank_provenance

    root = root.resolve()
    inventory_path = cross_root / "checkpoint_inventory.csv"
    inventory = read_csv(inventory_path)
    metadata = json.loads((nominal_checkpoint / "metadata.json").read_text())
    nominal_hash = sha256(nominal_checkpoint / "model.pt")
    if len(inventory) != 24 or nominal_hash != metadata["model_sha256"]:
        raise ValueError("Nominal checkpoint or inventory differs")
    if sha256(nominal_checkpoint / "optimizers.pt") != metadata["optimizer_sha256"]:
        raise ValueError("Nominal optimizer hash differs")
    keys = set()
    for row in inventory:
        key = (row["method"], row["training_parameter"], int(row["adaptation_seed"]))
        if (key in keys or row["method"] not in METHODS or
                row["training_parameter"] not in FAMILIES or
                int(row["adaptation_seed"]) not in ADAPTATION_SEEDS or
                float(row["training_severity"]) != 1.5 or
                int(row["snapshot_transitions"]) != 3000):
            raise ValueError(f"Invalid checkpoint identity: {key}")
        keys.add(key)
        path = local_source(row["snapshot_path"], root)
        manifest = local_source(row["manifest_path"], root)
        if (not path.is_file() or sha256(path) != row["snapshot_sha256"] or
                not manifest.is_file() or sha256(manifest) != row["manifest_sha256"] or
                row["nominal_model_sha256"] != nominal_hash or
                row["nominal_optimizer_sha256"] != metadata["optimizer_sha256"]):
            raise ValueError(f"Checkpoint provenance mismatch: {key}")
        row["local_snapshot_path"] = str(path)
    if len({row["initial_model_hash"] for row in inventory}) != 1:
        raise ValueError("Adapted runs have differing initial models")
    if bank_provenance(bank_dir)["expected_checkpoint_sha256"] != nominal_hash:
        raise ValueError("Bank nominal provenance differs")
    index = bank_index(bank_dir)
    banks = [row for row in index if row["condition"].get("parameter") in FAMILIES
             and float(row["condition"].get("severity", -1)) in SEVERITIES
             and row["condition"].get("schedule") == "fixed"]
    if len(banks) != 160:
        raise ValueError(f"Expected 160 held-out banks, found {len(banks)}")
    bank_keys = set()
    episodes = {(row["parameter"], float(row["severity"]), int(row["seed"])): row
                for row in read_csv(bank_dir / "episodes.csv")}
    for row in banks:
        condition = row["condition"]
        key = (condition["parameter"], float(condition["severity"]), int(row["seed"]))
        if key in bank_keys or key[2] not in EVALUATION_SEEDS or row["source"] != "closed_loop_frozen":
            raise ValueError(f"Invalid held-out bank identity: {key}")
        bank_keys.add(key)
        with np.load(bank_dir / row["file"], allow_pickle=False) as data:
            observations, actions, rewards = (data[name] for name in
                                              ("observations", "actions", "rewards"))
            if (observations.ndim != 2 or actions.ndim != 2 or rewards.ndim != 1 or
                    len(observations) != len(actions) + 1 or len(actions) != len(rewards) or
                    len(actions) < 3 or not all(np.isfinite(x).all() for x in
                                                (observations, actions, rewards))):
                raise ValueError(f"Misaligned bank arrays: {key}")
            steps = read_csv(bank_dir / (Path(row["file"]).stem + "-steps.csv"))
            if (len(steps) != len(rewards) or
                    any(int(step["episode_step"]) != i or
                        abs(float(step["reward"]) - float(rewards[i])) > 1e-8
                        for i, step in enumerate(steps))):
                raise ValueError(f"Step/reward alignment differs: {key}")
            if (not np.allclose(np.abs(actions).mean(axis=1),
                                [float(step["action_abs_mean"]) for step in steps], atol=1e-6) or
                    not np.allclose((np.abs(actions) >= .99).mean(axis=1),
                                    [float(step["action_saturation"]) for step in steps], atol=1e-6)):
                raise ValueError(f"Step/action alignment differs: {key}")
            episode = episodes.get(key)
            if (episode is None or episode["data_file"] != row["file"] or
                    abs(float(episode["episode_return"]) - float(rewards.sum())) > 1e-5):
                raise ValueError(f"Episode return alignment differs: {key}")
            row["transitions"] = len(actions)
            row["h3_windows"] = len(actions) - 2
    if len(bank_keys) != 160:
        raise ValueError("Incomplete bank condition/seed grid")
    result = {"status": "PASS", "checkpoint_count": 24, "frozen_checkpoint_count": 1,
              "bank_count": 160, "nominal_model_sha256": nominal_hash,
              "nominal_optimizer_sha256": metadata["optimizer_sha256"],
              "inventory_sha256": sha256(inventory_path),
              "bank_index_sha256": sha256(bank_dir / "dataset_index.json"),
              "reward_label_alignment": "PASS", "action_alignment": "PASS",
              "episode_boundary_alignment": "PASS"}
    return inventory, banks, result


def architecture_audit(inventory: list[dict], nominal_checkpoint: Path) -> None:
    """Resolve adapter/full snapshots and verify frozen encoder/reward tensors."""
    reference = resolved_model_state(torch.load(nominal_checkpoint / "model.pt",
                                                 map_location="cpu", weights_only=True))
    for row in inventory:
        payload = torch.load(row["local_snapshot_path"], map_location="cpu", weights_only=True)
        state = resolved_model_state(payload, reference)
        if state.keys() != reference.keys():
            raise ValueError("Model architecture keys differ")
        for key in reference:
            if state[key].shape != reference[key].shape or state[key].dtype != reference[key].dtype:
                raise ValueError(f"Model architecture tensor differs: {key}")
            if key.startswith(("_encoder.", "_reward.")) and not torch.equal(state[key], reference[key]):
                raise ValueError(f"Encoder/reward changed: {row['method']} {key}")


def load_bank(bank_dir: Path, row: dict) -> dict:
    """Read one audited episode; actions[t] and rewards[t] follow observations[t]."""
    from .evaluation_bank import load_trajectory

    bank = load_trajectory(bank_dir, row)
    with np.load(bank_dir / row["file"], allow_pickle=False) as data:
        rewards = data["rewards"].astype(np.float32, copy=True)
    return {**bank, "rewards": rewards}


def _model_values(model, cfg, observations: np.ndarray, actions: np.ndarray,
                  *, batch_size: int, horizon: int) -> tuple[np.ndarray, np.ndarray | None]:
    """All valid within-episode windows, with the historical autoregressive H3."""
    from common.math import two_hot_inv

    device = next(model.parameters()).device
    count = len(actions) - horizon + 1
    mse_parts, reward_parts = [], []
    with torch.no_grad():
        for start in range(0, count, batch_size):
            stop = min(count, start + batch_size)
            initial = torch.as_tensor(observations[start:stop], dtype=torch.float32, device=device)
            target = torch.as_tensor(observations[start + horizon:stop + horizon],
                                     dtype=torch.float32, device=device)
            latent = model.encode(initial, None)
            reward = None
            for h in range(horizon):
                action = torch.as_tensor(actions[start + h:stop + h],
                                         dtype=torch.float32, device=device)
                if h == 0 and horizon == 1:
                    reward = two_hot_inv(model.reward(latent, action, None), cfg).reshape(-1)
                latent = model.next(latent, action, None)
            error = (latent - model.encode(target, None)).square().mean(dim=-1)
            mse_parts.append(error.cpu().numpy())
            if reward is not None:
                reward_parts.append(reward.cpu().numpy())
    return np.concatenate(mse_parts), (np.concatenate(reward_parts) if reward_parts else None)


def evaluate_bank(model, cfg, bank: dict, *, batch_size: int = 2048) -> dict:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    observations = np.asarray(bank["observations"], dtype=np.float32)
    actions = np.asarray(bank["actions"], dtype=np.float32)
    rewards = np.asarray(bank["rewards"], dtype=np.float32)
    if len(observations) != len(actions) + 1 or len(actions) != len(rewards):
        raise ValueError("Observation/action/reward lengths differ")
    h1, predicted_rewards = _model_values(model, cfg, observations, actions,
                                           batch_size=batch_size, horizon=1)
    h3, _ = _model_values(model, cfg, observations, actions,
                          batch_size=batch_size, horizon=3)
    error = predicted_rewards - rewards
    values = (h1, h3, error)
    if any(not np.isfinite(v).all() for v in values):
        raise ValueError("Nonfinite prediction or reward error")
    return {"h1_mse": float(h1.mean(dtype=np.float64)),
            "h3_mse": float(h3.mean(dtype=np.float64)),
            "reward_mae": float(np.abs(error).mean(dtype=np.float64)),
            "reward_mse": float(np.square(error).mean(dtype=np.float64)),
            "reward_bias": float(error.mean(dtype=np.float64)),
            "h1_transitions": len(h1), "h3_windows": len(h3)}

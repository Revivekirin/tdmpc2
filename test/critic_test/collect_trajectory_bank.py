"""Collect a hashed frozen-MPC trajectory bank; not a MC reference bank."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from .audit import ROOT


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def run(*, checkpoint, output, seeds, horizon, parameter, severity, dry_run=False):
    checkpoint = Path(checkpoint).resolve(strict=True)
    model_file = checkpoint / "model.pt"
    metadata_file = checkpoint / "metadata.json"
    if not model_file.is_file() or not metadata_file.is_file():
        raise FileNotFoundError("Nominal checkpoint requires model.pt and metadata.json")
    metadata = json.loads(metadata_file.read_text())
    if metadata.get("model_sha256") != digest(model_file):
        raise ValueError("Nominal checkpoint hash differs from metadata")
    if horizon < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Require a positive horizon and distinct evaluation seeds")
    if parameter is None and severity != 1:
        raise ValueError("A shifted severity requires an explicit parameter")
    if parameter is not None and parameter not in ("torso_mass", "bthigh_damping"):
        raise ValueError("Unsupported physical parameter")
    if severity <= 0:
        raise ValueError("Severity must be positive")
    identity = {"checkpoint": str(checkpoint), "expected_checkpoint_sha256": metadata["model_sha256"],
                "seeds": seeds, "horizon": horizon, "parameter": parameter, "severity": severity,
                "continuation_policy": "frozen_mpc_eval_mode", "snapshot_replay_validated": False,
                "mc_reference_eligible": False}
    if dry_run:
        return identity

    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "tdmpc2"))
    from envs.nsgym.halfcheetah import HalfCheetah
    from envs.nsgym.severity import SeverityHalfCheetah
    from research.dynamics_shift.checkpoint_control_runner import load_agent
    from research.dynamics_shift.evaluation_bank import bank_index, bank_provenance

    if not torch.cuda.is_available():
        raise RuntimeError("Original TD-MPC2 requires CUDA")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "manifest.json", {"stage": "critic_diagnostic_trajectory_collection",
                                           **identity})
    started = time.perf_counter()
    agent = load_agent(model_file, checkpoint)
    index = []
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        agent._prev_mean.zero_()
        if parameter is None or severity == 1:
            environment = HalfCheetah(mode="nominal", seed=seed, max_episode_steps=horizon)
            condition = {"task": "nsgym-halfcheetah", "schedule": "nominal",
                         "parameter": parameter or "torso_mass", "severity": 1.0}
        else:
            environment = SeverityHalfCheetah(parameter=parameter, severity=severity,
                                              schedule="fixed", seed=seed, max_episode_steps=horizon)
            condition = {"task": "nsgym-halfcheetah", "schedule": "fixed",
                         "parameter": parameter, "severity": severity}
        try:
            observation, _ = environment.reset(seed=seed)
            observations = [np.asarray(observation, dtype=np.float32).copy()]
            actions, rewards, terminated_flags, truncated_flags = [], [], [], []
            with torch.no_grad():
                for step in range(horizon):
                    action = agent.act(torch.as_tensor(observation, dtype=torch.float32),
                                       t0=step == 0, eval_mode=True).detach().cpu().numpy()
                    observation, reward, terminated, truncated, _ = environment.step(action)
                    actions.append(np.asarray(action, dtype=np.float32).copy())
                    rewards.append(float(reward))
                    terminated_flags.append(bool(terminated))
                    truncated_flags.append(bool(truncated))
                    observations.append(np.asarray(observation, dtype=np.float32).copy())
                    if terminated or truncated:
                        break
            filename = f"trajectory-seed-{seed}.npz"
            path = output / filename
            np.savez_compressed(path, observations=np.stack(observations), actions=np.stack(actions),
                                rewards=np.asarray(rewards), terminated=np.asarray(terminated_flags),
                                truncated=np.asarray(truncated_flags))
            index.append({"file": filename, "sha256": digest(path), "seed": seed,
                          "condition": condition, "transitions": len(actions)})
        finally:
            environment.close()
    _write_json(output / "dataset_index.json", index)
    _write_json(output / "completion.json", {"status": "PASS", "trajectories": len(index),
                                                  "transitions": sum(row["transitions"] for row in index),
                                                  "runtime_seconds": time.perf_counter()-started,
                                                  "scope": "trajectory_bank_only_no_snapshot_replay"})
    bank_index(output)
    bank_provenance(output)
    return {"output": str(output), "trajectories": len(index), "transitions": sum(r["transitions"] for r in index)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    parser.add_argument("--horizon", type=int, default=1000)
    parser.add_argument("--parameter", choices=("torso_mass", "bthigh_damping"))
    parser.add_argument("--severity", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(checkpoint=args.checkpoint, output=args.output,
                         seeds=args.seeds, horizon=args.horizon,
                         parameter=args.parameter, severity=args.severity,
                         dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()

"""Measured nominal Q calibration on a full-length, validated trajectory bank."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

from ..collect_trajectory_bank import digest
from ..common.validation import verified_trajectory, load_frozen_agent, write_result
from ..validate_mc_reference import run as mc_reference


def _validation(path, *, model_hash, bank_hash, bank_file_hash, kind):
    value = json.loads(Path(path).read_text())
    if value.get("status") != "PASS" or value.get("checkpoint_sha256") != model_hash:
        raise ValueError(f"{kind} validation did not pass for this checkpoint")
    if kind == "runtime" and value.get("bank_index_sha256") != bank_hash:
        raise ValueError("Runtime validation uses a different bank index")
    if value.get("bank_file_sha256") != bank_file_hash:
        raise ValueError(f"{kind} validation uses a different trajectory")
    required = ({"td_target_wrapper_parity": "PASS", "fixed_action_seed_replay": "PASS"}
                if kind == "runtime" else {"restored_trajectory": "PASS", "planner_state": "PASS"})
    if any(value.get("checks", {}).get(k) != expected for k, expected in required.items()):
        raise ValueError(f"{kind} validation is incomplete")


def run(*, checkpoint, bank, output, runtime_validation, snapshot_validation,
        steps, reference_horizon, mc_samples, policy, resume=False):
    import torch

    data = verified_trajectory(checkpoint, bank, nominal_only=True)
    from common import math as tdmath
    if (data["horizon"] != 1000 or len(data["actions"]) != 1000 or
            reference_horizon < 500):
        raise ValueError("E01 requires a complete 1000-step bank and a horizon of at least 500")
    if not steps or len(set(steps)) != len(steps) or any(
            step <= 0 or step + reference_horizon > 1000 for step in steps):
        raise ValueError("Invalid E01 snapshot steps/horizon")
    bank_hash = digest(data["bank"] / "dataset_index.json")
    _validation(runtime_validation, model_hash=data["model_hash"], bank_hash=bank_hash,
                bank_file_hash=data["record"]["sha256"], kind="runtime")
    _validation(snapshot_validation, model_hash=data["model_hash"], bank_hash=bank_hash,
                bank_file_hash=data["record"]["sha256"], kind="snapshot")
    output = Path(output)
    identity = {"experiment": "E01", "checkpoint_sha256": data["model_hash"],
                "bank_index_sha256": bank_hash, "bank_file_sha256": data["record"]["sha256"],
                "evaluation_seed": data["seed"], "steps": steps,
                "reference_horizon": reference_horizon, "mc_samples": mc_samples,
                "reference_policy": policy, "runtime_validation": str(Path(runtime_validation).resolve()),
                "snapshot_validation": str(Path(snapshot_validation).resolve())}
    if resume:
        if json.loads((output / "manifest.json").read_text()) != identity:
            raise ValueError("E01 resume identity differs")
        completion = output / "completion.json"
        if completion.is_file() and json.loads(completion.read_text()).get("status") == "PASS":
            return {"output": str(output), "status": "PASS", "resumed": True}
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_result(output / "manifest.json", identity)
    (output / "rollouts").mkdir(exist_ok=True)
    agent = load_frozen_agent(data["checkpoint"])
    metadata = json.loads((data["checkpoint"] / "metadata.json").read_text())
    rows = []
    started = time.perf_counter()
    for step in steps:
        raw_path = output / "rollouts" / f"step-{step:04d}.json"
        if resume and raw_path.is_file():
            raw = json.loads(raw_path.read_text())
            if (raw.get("status") != "PASS" or raw.get("snapshot_step") != step or
                    raw.get("bank_file_sha256") != data["record"]["sha256"] or
                    raw.get("mc_samples") != mc_samples):
                raise ValueError(f"Invalid resumed E01 record: {raw_path}")
        else:
            raw = mc_reference(checkpoint=data["checkpoint"], bank=data["bank"],
                output=raw_path, step=step, reference_horizon=reference_horizon,
                mc_samples=mc_samples, policy=policy)
        with torch.no_grad():
            obs = torch.as_tensor(data["observations"][step:step+1], dtype=torch.float32,
                                  device=agent.device)
            action = torch.as_tensor(data["actions"][step:step+1], dtype=torch.float32,
                                     device=agent.device)
            z = agent.model.encode(obs, None)
            logits = agent.model.Q(z, action, None, return_type="all")
            decoded = tdmath.two_hot_inv(logits, agent.cfg).flatten()
        rows.append({"experiment_id": "E01", "condition_id": "nominal",
                     "shift_type": "nominal", "shift_ratio": 1.0,
                     "pretrained_seed": metadata["config"].get("seed"),
                     "adaptation_seed": "none", "evaluation_seed": data["seed"],
                     "trajectory_id": data["record"]["file"], "snapshot_id": f"{data['seed']}:{step}",
                     "checkpoint_id": data["checkpoint"].name,
                     "reference_policy": raw["reference_policy"],
                     "reference_objective": raw["reference_objective"],
                     "reference_horizon": reference_horizon, "mc_samples": mc_samples,
                     "mc_standard_error": raw["mc_standard_error"],
                     "method": "frozen", "evaluation_mode": "native",
                     "q_online": float(decoded.mean().item()),
                     "q_ensemble_min": float(decoded.min().item()),
                     "q_ensemble_max": float(decoded.max().item()),
                     "q_reference": raw["q_reference"],
                     "q_reference_terminal_bootstrap": raw["q_reference_terminal_bootstrap"],
                     "checkpoint_sha256": data["model_hash"],
                     "bank_sha256": data["record"]["sha256"]})
    with (output / "measured_pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_result(output / "completion.json", {"status": "PASS", "samples": len(rows),
                "mc_samples_per_state": mc_samples, "runtime_seconds": time.perf_counter()-started,
                "interpretation": "descriptive_nominal_pilot_not_independent_pretrained_seeds"})
    return {"output": str(output), "samples": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-validation", type=Path, required=True)
    parser.add_argument("--snapshot-validation", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--reference-horizon", type=int, default=900)
    parser.add_argument("--mc-samples", type=int, default=4)
    parser.add_argument("--policy", choices=("prior", "mpc"), default="prior")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(checkpoint=args.checkpoint, bank=args.bank,
        output=args.output, runtime_validation=args.runtime_validation,
        snapshot_validation=args.snapshot_validation, steps=args.steps,
        reference_horizon=args.reference_horizon, mc_samples=args.mc_samples,
        policy=args.policy, resume=args.resume), indent=2))


if __name__ == "__main__":
    main()

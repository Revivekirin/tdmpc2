#!/usr/bin/env python3
"""Matched native HalfCheetah MPC returns for persisted predictor directions."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tdmpc2"))

import torch
from research.dynamics_shift.checkpoints import (  # noqa: E402
    file_sha256, load_checkpoint, model_hashes, state_hash,
)
from research.dynamics_shift.flatness import PredictorGeometry, predictor_perturbation  # noqa: E402
from research.dynamics_shift.flatness_evaluation import score_bank  # noqa: E402

SEEDS = tuple(range(43000007, 43000012))
CONDITIONS = {"nominal": (2, 1.0, "fixed"), "shifted": (5, 2.0, "fixed")}
DIRECTIONS = ("baseline", "random_plus", "random_minus", "optimized_shifted")


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _hash_observation(value):
    import numpy as np
    return hashlib.sha256(np.asarray(value, dtype=np.float32).tobytes()).hexdigest()


def _local_source(path):
    """Map a copied provenance path to this checkout, then verify its hash."""
    original = Path(path)
    if original.is_file():
        return original
    marker = ("results", "nsgym")
    parts = original.parts
    for index in range(len(parts) - 1):
        if parts[index:index + 2] == marker:
            candidate = ROOT.joinpath(*parts[index:])
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(original)


def _inputs(first_order_root, nominal_dir, flatness_root=None):
    completion = json.loads((first_order_root / "completion.json").read_text())
    if completion["status"] != "PASS" or completion["radius"] != .003 or completion["rows"] != 160:
        raise ValueError("First-order study is not the complete radius-.003 result")
    if file_sha256(first_order_root / "first_order_curvature.csv") != completion["first_order_csv_sha256"]:
        raise ValueError("First-order CSV hash mismatch")
    index_path = first_order_root / "perturbations.json"
    if file_sha256(index_path) != completion["perturbations_json_sha256"]:
        raise ValueError("Perturbation index hash mismatch")
    records = json.loads(index_path.read_text())
    if len(records) != 16:
        raise ValueError("Expected four persisted directions per model")
    by_model = {}
    for record in records:
        path = Path(record["path"])
        if not path.is_file():
            path = first_order_root / record["model"] / f'{record["kind"]}.pt'
        if file_sha256(path) != record["file_sha256"]:
            raise ValueError(f"Perturbation file hash mismatch: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["metadata"]["source_checkpoint_sha256"] != record["source_checkpoint_sha256"] or \
                state_hash(payload["tensors"]) != record["tensor_sha256"]:
            raise ValueError(f"Perturbation tensor hash mismatch: {path}")
        by_model.setdefault(record["model"], {})[record["kind"]] = (record, payload["tensors"])
    if set(by_model) != {"frozen", *(f"dynamics_only_{seed}" for seed in (42000001,42000002,42000003))} or \
            any(set(items) != set(DIRECTIONS[1:]) | {"optimized_nominal"} for items in by_model.values()):
        raise ValueError("Perturbation model/direction inventory mismatch")
    nominal = load_checkpoint(nominal_dir, expected_task="nsgym-halfcheetah", expected_action_dim=6)
    source_root = flatness_root or Path(completion["source_flatness_root"])
    if file_sha256(source_root / "completion.json") != completion["source_flatness_completion_sha256"]:
        raise ValueError("Source flatness completion hash mismatch")
    sources = {}
    for model_label in by_model:
        manifest = json.loads((source_root / f"{model_label}_cal_shifted/manifest.json").read_text())
        snapshot_path = _local_source(manifest["checkpoint"])
        if file_sha256(snapshot_path) != manifest["checkpoint_sha256"]:
            raise ValueError("Source checkpoint hash mismatch")
        selected = nominal if model_label == "frozen" else load_checkpoint(
            nominal_dir, snapshot_path, expected_task="nsgym-halfcheetah",
            expected_action_dim=6)
        if selected.descriptor.source_sha256 != manifest["checkpoint_sha256"]:
            raise ValueError("Source checkpoint descriptor mismatch")
        if any(record["source_checkpoint_sha256"] != selected.descriptor.source_sha256
               for record, _ in by_model[model_label].values()):
            raise ValueError("Perturbation checkpoint parent mismatch")
        sources[model_label] = selected
    return completion, by_model, sources


def _control_banks(bank_root):
    """Bind fixed control-seed banks to the original frozen dataset index."""
    index_path = bank_root / "dataset_index.json"
    index = json.loads(index_path.read_text())
    entries = index["files"] if isinstance(index, dict) else index
    by_name = {entry["file"]: entry for entry in entries}
    if len(by_name) != len(entries):
        raise ValueError("Duplicate prediction-bank index entries")
    selected = {}
    for condition, (bank_number, multiplier, schedule) in CONDITIONS.items():
        for seed in SEEDS:
            filename = f"condition-{bank_number:02d}-seed-{seed}.npz"
            entry = by_name[filename]
            physical = entry["condition"]
            if (entry["seed"] != seed or entry["source"] != "closed_loop_frozen" or
                    physical != dict(family="damping", parameter="bthigh_damping",
                                     severity=multiplier, schedule=schedule)):
                raise ValueError(f"Prediction-bank protocol mismatch: {filename}")
            bank = bank_root / filename
            if file_sha256(bank) != entry["sha256"]:
                raise ValueError(f"Prediction-bank hash mismatch: {bank}")
            selected[(condition, seed)] = (bank, entry["sha256"])
    return selected, file_sha256(index_path)


def _episode(agent, condition, seed, expected_multiplier):
    import numpy as np
    import run_dynamics_only_ttt as ttt
    ttt.seeded(seed)
    agent._prev_mean.zero_()
    env = ttt.SeverityHalfCheetah(parameter="bthigh_damping", severity=expected_multiplier,
        schedule="nominal" if condition == "nominal" else "fixed", max_episode_steps=1000)
    try:
        obs, _ = env.reset(seed=seed)
        initial_sha = _hash_observation(obs)
        nominal_value = env.nominal_value
        total = 0.0
        velocity_total = 0.0
        velocity_count = 0
        saturation_count = 0
        action_count = 0
        with torch.no_grad():
            for step in range(1000):
                action = agent.act(torch.as_tensor(obs, dtype=torch.float32),
                                   t0=(step == 0), eval_mode=True).detach().cpu().numpy()
                if not np.isfinite(action).all():
                    raise FloatingPointError("Nonfinite controller action")
                saturation_count += int(np.count_nonzero(np.abs(action) >= .99))
                action_count += action.size
                obs, reward, terminated, truncated, info = env.step(action)
                if "x_velocity" in info:
                    velocity_total += float(info["x_velocity"])
                    velocity_count += 1
                if not (np.isfinite(obs).all() and math.isfinite(float(reward))):
                    raise FloatingPointError("Nonfinite control rollout")
                if abs(env.readback() - nominal_value * expected_multiplier) > 1e-10:
                    raise AssertionError("Physical parameter readback differs")
                total += float(reward)
                if terminated or truncated:
                    if step != 999 or terminated or not truncated:
                        raise ValueError("Incomplete HalfCheetah episode")
                    return dict(episode_return=total, episode_length=step + 1,
                                initial_observation_sha256=initial_sha,
                                nominal_damping=nominal_value,
                                applied_damping=env.readback(), terminated=False,
                                truncated=True,
                                mean_forward_velocity=(velocity_total/velocity_count
                                                       if velocity_count else None),
                                action_saturation=saturation_count/action_count)
        raise ValueError("HalfCheetah episode did not truncate")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-order-root", type=Path, required=True)
    parser.add_argument("--flatness-root", type=Path,
                        help="Copied v2 loss results; required when provenance paths differ")
    parser.add_argument("--nominal", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    first_order, perturbations, sources = _inputs(args.first_order_root, args.nominal,
                                                 args.flatness_root)
    banks, bank_index_sha = _control_banks(args.bank_root)
    args.output.mkdir(parents=True, exist_ok=False)
    missing, mismatched = [], {}
    recorded_versions = json.loads((args.nominal / "metadata.json").read_text())["provenance"]["versions"]
    for package in ("ns_gym", "gymnasium", "mujoco", "tensordict", "torchrl",
                    "torch", "numpy", "hydra-core", "omegaconf"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            missing.append(package)
            continue
        if package in recorded_versions and version != recorded_versions[package]:
            mismatched[package] = dict(expected=recorded_versions[package], actual=version)
    if not torch.cuda.is_available() or missing or mismatched:
        _write(args.output / "completion.json", dict(status="BLOCKED", stage="control_preflight",
            reason="Native TDMPC2 requires cuda:0 and the pinned NS-Gym/MuJoCo runtime",
            cuda_available=torch.cuda.is_available(), missing_packages=missing,
            version_mismatches=mismatched,
            first_order_completion_sha256=file_sha256(args.first_order_root / "completion.json"),
            checkpoint_sha256={k:v.descriptor.source_sha256 for k,v in sources.items()},
            bank_index_sha256=bank_index_sha,
            episodes_executed=0, source_sha256=file_sha256(Path(__file__))))
        print(args.output / "completion.json")
        return
    import run_dynamics_only_ttt as ttt
    ttt.dependencies()
    rows = []
    csv_path = args.output / "episodes.csv"
    fieldnames = ("model", "checkpoint_sha256", "condition", "evaluation_seed", "direction",
        "radius", "perturbation_tensor_sha256", "prediction_bank_sha256",
        "fixed_bank_base_loss", "fixed_bank_perturbed_loss", "fixed_bank_loss_change",
        "episode_return", "baseline_return", "paired_delta_return", "episode_length",
        "initial_observation_sha256", "nominal_damping", "applied_damping")
    with csv_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for model_label, selected in sources.items():
            agent, _ = ttt.load_agent(argparse.Namespace(checkpoint=args.nominal, synthetic=False))
            agent.model._dynamics.load_state_dict(selected.model._dynamics.state_dict(), strict=True)
            agent.model.requires_grad_(False)
            agent.model.eval()
            baseline_hashes = model_hashes(agent.model)
            if baseline_hashes != selected.descriptor.component_hashes:
                raise ValueError("Native agent differs from canonical selected checkpoint")
            auxiliary_hash = ttt.tree_hash(ttt.aux_state(agent))
            geometry = PredictorGeometry.from_model(agent.model)
            deltas = {"baseline": tuple(torch.zeros_like(p) for p in geometry.parameters(agent.model))}
            for kind in DIRECTIONS[1:]:
                record, tensors = perturbations[model_label][kind]
                delta = tuple(tensors[name].to(device=p.device, dtype=p.dtype)
                              for name,p in zip(geometry.names, geometry.parameters(agent.model)))
                if set(tensors) != set(geometry.names):
                    raise ValueError("Perturbation parameter layout differs")
                geometry.verify(delta, .003)
                deltas[kind] = delta
            for condition, (bank_number, multiplier, _) in CONDITIONS.items():
                for seed in SEEDS:
                    bank, bank_sha = banks[(condition, seed)]
                    base_loss = score_bank(agent.model, bank, bank_sha).latent_mse
                    baseline = None
                    initial_sha = None
                    for kind in DIRECTIONS:
                        delta = deltas[kind]
                        with predictor_perturbation(agent.model, geometry, delta,
                                                    0 if kind == "baseline" else .003):
                            changed = model_hashes(agent.model)
                            if any(changed[key] != value for key,value in baseline_hashes.items()
                                   if key not in ("model", "dynamics")):
                                raise AssertionError("Nonpredictor state changed")
                            bank_loss = score_bank(agent.model, bank, bank_sha).latent_mse
                            result = _episode(agent, condition, seed, multiplier)
                        if model_hashes(agent.model) != baseline_hashes or \
                                ttt.tree_hash(ttt.aux_state(agent)) != auxiliary_hash or \
                                file_sha256(selected.descriptor.path) != selected.descriptor.source_sha256:
                            raise AssertionError("Model, optimizer, or source changed after episode")
                        if kind == "baseline":
                            baseline = result["episode_return"]
                            initial_sha = result["initial_observation_sha256"]
                        elif result["initial_observation_sha256"] != initial_sha:
                            raise AssertionError("Paired episodes have different initial observations")
                        tensor_sha = None if kind == "baseline" else perturbations[model_label][kind][0]["tensor_sha256"]
                        row = dict(model=model_label, checkpoint_sha256=selected.descriptor.source_sha256,
                            condition=condition, evaluation_seed=seed, direction=kind,
                            radius=0 if kind == "baseline" else .003,
                            perturbation_tensor_sha256=tensor_sha, prediction_bank_sha256=bank_sha,
                            fixed_bank_base_loss=base_loss, fixed_bank_perturbed_loss=bank_loss,
                            fixed_bank_loss_change=bank_loss-base_loss,
                            episode_return=result["episode_return"], baseline_return=baseline,
                            paired_delta_return=result["episode_return"]-baseline,
                            episode_length=result["episode_length"],
                            initial_observation_sha256=initial_sha,
                            nominal_damping=result["nominal_damping"],
                            applied_damping=result["applied_damping"])
                        writer.writerow(row); stream.flush(); rows.append(row)
    from research.dynamics_shift.reporting.flatness_control import build_control_report
    report = build_control_report(args.output, rows)
    _write(args.output / "completion.json", dict(status="PASS", episodes_executed=len(rows),
        expected_episodes=4*2*5*4, seeds=SEEDS, conditions=list(CONDITIONS),
        source_sha256=file_sha256(Path(__file__)), csv_sha256=file_sha256(csv_path),
        first_order_completion_sha256=file_sha256(args.first_order_root / "completion.json"),
        bank_index_sha256=bank_index_sha,
        report_source_sha256=file_sha256(ROOT / "tdmpc2/research/dynamics_shift/reporting/flatness_control.py"),
        report=report))
    print(args.output)


if __name__ == "__main__":
    main()

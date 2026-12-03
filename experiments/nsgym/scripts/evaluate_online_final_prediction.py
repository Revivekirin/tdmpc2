#!/usr/bin/env python3
"""Read-only H1/H3 evaluation of one final online snapshot on frozen banks."""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tdmpc2.research.dynamics_shift.checkpoints import file_sha256, load_checkpoint
from evaluate_objective_matrix_prediction import checked_bank, prediction_mse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="Omit for Frozen")
    parser.add_argument("--method", choices=("Frozen", "D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM"), required=True)
    parser.add_argument("--parameter", choices=("bthigh_damping", "torso_mass"), required=True)
    parser.add_argument("--severity", type=float, required=True)
    parser.add_argument("--adaptation-seed", type=int, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--evaluation-seed-count", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.evaluation_seed_count <= 20:
        parser.error("Evaluation seed count must be 1..20")
    seeds = list(range(43000001, 43000001 + args.evaluation_seed_count))
    if args.method == "Frozen" and args.snapshot is not None or args.method != "Frozen" and args.snapshot is None:
        parser.error("Frozen has no adaptation snapshot; adaptive methods require one")
    loaded = load_checkpoint(args.checkpoint, args.snapshot, expected_task="nsgym-halfcheetah", expected_action_dim=6)
    if args.snapshot is not None:
        identity = loaded.descriptor.adaptation_identity
        if (identity["parameter"] != args.parameter or float(identity["severity"]) != args.severity or
                int(identity["adaptation_seed"]) != args.adaptation_seed or loaded.descriptor.transitions != 3000):
            raise ValueError("Final snapshot identity or budget mismatch")
        if loaded.descriptor.format != ("dynamics_q" if args.method.startswith("DQ") else "dynamics_only"):
            raise ValueError("Method and snapshot format differ")
        strategy = loaded.descriptor.adaptation_configuration.get("predictor_update_strategy", "adam")
        expected = "sam_adam" if args.method.endswith("SAM") else "adam"
        if strategy != expected:
            raise ValueError("Predictor strategy mismatch")
    import torch
    model = loaded.model.to(args.device)
    model.eval()
    index_path = args.frozen / "dataset_index.json"
    index = json.loads(index_path.read_text())
    banks = {}
    for entry in index:
        condition = entry["condition"]
        key = (condition["parameter"], float(condition["severity"]), int(entry["seed"]))
        if key in banks:
            raise ValueError("Duplicate frozen bank key")
        banks[key] = entry
    rows = []
    with torch.inference_mode():
        for seed in seeds:
            entry = banks[(args.parameter, args.severity, seed)]
            if entry["source"] != "closed_loop_frozen" or entry["condition"]["schedule"] != "fixed":
                raise ValueError("Unexpected frozen bank protocol")
            path = args.frozen / entry["file"]
            observations, actions = checked_bank(path, entry["sha256"], (1001, 17), (1000, 6), file_sha256)
            mse = prediction_mse(model, observations, actions, args.device, max_horizon=3)
            for horizon in (1, 3):
                rows.append(dict(method=args.method, parameter=args.parameter, severity=args.severity,
                                 adaptation_seed=args.adaptation_seed, evaluation_seed=seed, horizon=horizon,
                                 latent_mse=mse[horizon], bank_file=entry["file"], bank_sha256=entry["sha256"]))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "prediction.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(status="PASS", method=args.method, parameter=args.parameter, severity=args.severity,
                    adaptation_seed=args.adaptation_seed, evaluation_seeds=seeds,
                    checkpoint_sha256=loaded.descriptor.nominal_sha256,
                    snapshot_sha256=loaded.descriptor.source_sha256 if args.snapshot else None,
                    bank_index_sha256=file_sha256(index_path), prediction_sha256=file_sha256(args.output / "prediction.csv"),
                    horizons=[1, 3], device=args.device, optimizer_steps=0, replay_writes=0)
    (args.output / "completion.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print("PASS", args.output, flush=True)


if __name__ == "__main__":
    main()

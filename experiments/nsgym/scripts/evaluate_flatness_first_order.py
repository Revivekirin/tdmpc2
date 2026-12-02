#!/usr/bin/env python3
"""Interpret saved HalfCheetah radius-.003 results and persist exact directions."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))

import torch
from research.dynamics_shift.checkpoints import (  # noqa: E402
    file_sha256, load_checkpoint, model_hashes, state_hash,
)
from research.dynamics_shift.composer import CheckpointComposer  # noqa: E402
from research.dynamics_shift.flatness import PredictorGeometry, maximize_loss  # noqa: E402
from research.dynamics_shift.flatness_evaluation import (  # noqa: E402
    differentiable_bank_loss, first_order_pair,
)


def _write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def _saved_direction(path, geometry, model, delta, metadata):
    named = {name: tensor.detach().cpu().clone() for name, tensor in zip(geometry.names, delta)}
    payload = dict(metadata=metadata, tensors=named)
    with path.open("xb") as stream:
        torch.save(payload, stream)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if loaded["metadata"] != metadata or set(loaded["tensors"]) != set(named) or any(
            not torch.equal(loaded["tensors"][name], value) for name, value in named.items()):
        raise AssertionError("Persisted perturbation round-trip differs")
    restored = tuple(loaded["tensors"][name].to(device=p.device, dtype=p.dtype)
                     for name, p in zip(geometry.names, geometry.parameters(model)))
    geometry.verify(restored, metadata["radius"])
    return restored, dict(path=str(path.resolve()), file_sha256=file_sha256(path),
                          tensor_sha256=state_hash(named), **metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flatness-root", type=Path, required=True)
    parser.add_argument("--nominal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    previous = json.loads((args.flatness_root / "completion.json").read_text())
    if (previous["status"] != "PASS" or previous["task"] != "nsgym-halfcheetah" or
            previous["steps"] != 50 or previous["starts"] != 3 or
            previous["directions"] != 8 or .003 not in previous["radii"] or
            previous["heldout_seeds"] != list(range(43000002, 43000007)) or
            len(previous["runs"]) != 8):
        raise ValueError("Unexpected source flatness protocol")
    nominal = load_checkpoint(args.nominal, expected_task="nsgym-halfcheetah", expected_action_dim=6)
    composer = CheckpointComposer(nominal)
    if nominal.descriptor.source_sha256 != next(
            json.loads((args.flatness_root / x["directory"] / "manifest.json").read_text())
            for x in previous["runs"] if x["model"] == "frozen")["nominal_sha256"]:
        raise ValueError("Nominal checkpoint identity changed")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, files, validation = [], [], []
    for model_label in ("frozen", "dynamics_only_42000001", "dynamics_only_42000002",
                        "dynamics_only_42000003"):
        run_dirs = {condition: args.flatness_root / f"{model_label}_cal_{condition}"
                    for condition in ("nominal", "shifted")}
        manifests = {condition: json.loads((directory / "manifest.json").read_text())
                     for condition, directory in run_dirs.items()}
        for condition, directory in run_dirs.items():
            m = manifests[condition]
            if file_sha256(directory / "measurements.csv") != m["csv_sha256"]:
                raise ValueError("Prior measurement CSV hash mismatch")
            if (file_sha256(Path(m["checkpoint"])) != m["checkpoint_sha256"] or
                    file_sha256(Path(m["calibration_bank"]["path"])) != m["calibration_bank"]["sha256"] or
                    any(file_sha256(Path(b["path"])) != b["sha256"] for b in m["heldout_banks"])):
                raise ValueError("Prior source checkpoint or bank hash mismatch")
        if model_label == "frozen":
            selected, controller = nominal, composer.compose("frozen")
        else:
            snapshot = Path(manifests["shifted"]["checkpoint"])
            selected = load_checkpoint(args.nominal, snapshot,
                                       expected_task="nsgym-halfcheetah", expected_action_dim=6)
            controller = composer.compose("dynamics_only", selected)
        model = controller.model
        geometry = PredictorGeometry.from_model(model)
        before = model_hashes(model)
        model_dir = args.output / model_label
        model_dir.mkdir(exist_ok=False)
        random = tuple(.003 * d for d in geometry.random_direction(model, previous["perturbation_seed"]))
        random, record = _saved_direction(model_dir / "random_plus.pt", geometry, model, random,
            dict(model=model_label, kind="random_plus", radius=.003, direction_seed=7,
                 source_checkpoint_sha256=selected.descriptor.source_sha256))
        files.append(record)
        _, negative_record = _saved_direction(model_dir / "random_minus.pt", geometry, model,
            tuple(-d for d in random), dict(model=model_label, kind="random_minus", radius=.003,
            direction_seed=7, source_checkpoint_sha256=selected.descriptor.source_sha256))
        files.append(negative_record)
        candidates = {"random": random}
        for condition in ("nominal", "shifted"):
            m = manifests[condition]
            calibration = m["calibration_bank"]
            loss = differentiable_bank_loss(model, Path(calibration["path"]), calibration["sha256"])
            candidate, calibrated = maximize_loss(model, geometry, loss, .003, steps=50, starts=3,
                                                    seed=previous["perturbation_seed"] + 8)
            candidate, record = _saved_direction(model_dir / f"optimized_{condition}.pt",
                geometry, model, candidate, dict(model=model_label, kind=f"optimized_{condition}",
                radius=.003, calibration_bank_sha256=calibration["sha256"],
                ascent_seed=previous["perturbation_seed"] + 8, steps=50, starts=3,
                source_checkpoint_sha256=selected.descriptor.source_sha256))
            files.append(record)
            recorded = [float(row["optimized_calibration_loss"]) for row in
                csv.DictReader((run_dirs[condition] / "measurements.csv").open())
                if row["perturbation_kind"] == "optimized" and float(row["radius"]) == .003]
            if not recorded or not all(math.isclose(calibrated, value, rel_tol=1e-6, abs_tol=5e-8)
                                        for value in recorded):
                raise ValueError("Reconstructed candidate calibration fingerprint differs")
            candidates[f"optimized_{condition}"] = candidate
        for condition in ("nominal", "shifted"):
            m = manifests[condition]
            recorded = {(row["bank"], row["perturbation_kind"], int(row["direction"]), int(row["sign"])):row
                for row in csv.DictReader((run_dirs[condition] / "measurements.csv").open())
                if float(row["radius"]) == .003}
            for bank in m["heldout_banks"]:
                label, path, sha = bank["label"], Path(bank["path"]), bank["sha256"]
                for kind, delta in (("random", candidates["random"]),
                                    ("optimized", candidates[f"optimized_{condition}"])):
                    metrics = first_order_pair(model, geometry, path, sha, delta)
                    direction_id = 0 if kind == "random" else -1
                    prior_plus = recorded[(label, kind, direction_id, 1)]
                    plus_error = abs(metrics["plus_loss"] - float(prior_plus["perturbed_loss"]))
                    minus_error = None
                    if kind == "random":
                        prior_minus = recorded[(label, kind, direction_id, -1)]
                        minus_error = abs(metrics["minus_loss"] - float(prior_minus["perturbed_loss"]))
                    match = plus_error <= 5e-8 and (minus_error is None or minus_error <= 5e-8)
                    if not match:
                        raise ValueError("Reconstruction disagrees with prior held-out loss fingerprint")
                    validation.append(dict(model=model_label, calibration=condition, bank=label,
                                           kind=kind, plus_abs_error=plus_error,
                                           minus_abs_error=minus_error))
                    rows.append(dict(model=model_label, checkpoint_sha256=selected.descriptor.source_sha256,
                        encoder_sha256=before["encoder"], calibration_condition=condition,
                        bank=label, bank_sha256=sha, evaluation_seed=int(label.rsplit("_", 1)[-1]),
                        bank_condition=label.split("_", 1)[0], direction_kind=kind,
                        perturbation_sha256=next(x["tensor_sha256"] for x in files if
                            x["model"] == model_label and x["kind"] ==
                                ("random_plus" if kind == "random" else f"optimized_{condition}")),
                        **metrics))
        if model_hashes(model) != before or file_sha256(selected.descriptor.path) != selected.descriptor.source_sha256:
            raise AssertionError("Model or checkpoint changed")
    path = args.output / "first_order_curvature.csv"
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    _write_json(args.output / "perturbations.json", files)
    _write_json(args.output / "completion.json", dict(status="PASS", radius=.003,
        source_flatness_completion_sha256=file_sha256(args.flatness_root / "completion.json"),
        source_flatness_root=str(args.flatness_root.resolve()),
        rows=len(rows), prior_fingerprint_checks=len(validation),
        maximum_prior_loss_abs_error=max(max(x["plus_abs_error"], x["minus_abs_error"] or 0)
                                         for x in validation),
        first_order_csv_sha256=file_sha256(path),
        perturbations_json_sha256=file_sha256(args.output / "perturbations.json"),
        script_sha256=file_sha256(Path(__file__))))
    print(args.output)


if __name__ == "__main__":
    main()

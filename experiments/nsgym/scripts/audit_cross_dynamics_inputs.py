#!/usr/bin/env python3
"""Discover and hash registered 3000-transition online checkpoints from manifests."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(value):
    """Match the research training_support.tree_hash tensor/tree convention."""
    import torch
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())
    visit(value)
    return digest.hexdigest()

METHOD_ROOTS = {
    "D-Adam": "dynamics-only-750k-v1/runs/fixed-decision",
    "D-SAM": "online-sam-grid12-v1/d-sam",
    "DQ-Adam": "dynamics-q-750k-v1/runs/fixed-decision",
    "DQ-SAM": "online-sam-grid12-v1/dq-sam",
}
PARAMETERS = ("bthigh_damping", "torso_mass")
ADAPTATION_SEEDS = (42000001, 42000002, 42000003)
CORE = ("tdmpc2/tdmpc2.py", "tdmpc2/common/world_model.py",
        "tdmpc2/envs/nsgym/severity.py")


def inventory(results):
    import torch
    nominal = results / "nominal-server4-20261108-nohup-01/checkpoint-000750000"
    nominal_sha = file_sha256(nominal / "model.pt")
    optimizer_sha = file_sha256(nominal / "optimizers.pt")
    if nominal_sha != "f44afd1992e194fd0d70b766398de7ad3d0ca880c55b46e3b8c34ad9dade013b":
        raise ValueError("Nominal checkpoint differs from registered 750k model")
    discovered = {}
    for method, subdir in METHOD_ROOTS.items():
        for snapshot in sorted((results / subdir).rglob("snapshot-0003000.pt")):
            payload = torch.load(snapshot, map_location="cpu", weights_only=False)
            identity = payload["identity"]
            parameter, severity, seed = identity["parameter"], float(identity["severity"]), int(identity["adaptation_seed"])
            if parameter not in PARAMETERS or severity != 1.5 or seed not in ADAPTATION_SEEDS:
                continue
            key = method, parameter, seed
            if key in discovered:
                raise ValueError(f"Duplicate final checkpoint {key}")
            manifest_path = snapshot.parent / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            completion = json.loads((snapshot.parent / "completion.json").read_text())
            if completion["status"] != "PASS":
                raise ValueError(f"Incomplete training run: {snapshot}")
            snapshot_sha = file_sha256(snapshot)
            if completion.get("snapshot_sha256") and completion["snapshot_sha256"] != snapshot_sha:
                raise ValueError(f"Snapshot differs from completion record: {snapshot}")
            if manifest["identity"] != identity or payload["checkpoint_sha256"] != nominal_sha:
                raise ValueError(f"Identity or nominal source mismatch: {snapshot}")
            nominal_config = manifest["checkpoint_metadata"]["config"]
            planner_contract = dict(task="nsgym-halfcheetah", action_dim=6,
                episode_length=1000, horizon=3, num_samples=512, iterations=6,
                num_elites=64, mpc=True, episodic=False)
            if any(nominal_config.get(name) != value for name, value in planner_contract.items()):
                raise ValueError(f"Native MPC or environment contract differs: {snapshot}")
            if identity["schedule"] != "fixed" or identity.get("synthetic", False):
                raise ValueError(f"Nonfixed or synthetic adaptation: {snapshot}")
            config = payload["configuration"]
            strategy = config.get("predictor_update_strategy", "adam")
            expected = "sam_adam" if method.endswith("SAM") else "adam"
            if strategy != expected or config["evaluation_seeds"] != list(range(43000001, 43000021)):
                raise ValueError(f"Strategy or held-out split mismatch: {snapshot}")
            final_budget = config.get("snapshot_budgets", [config.get("transitions")])[-1]
            if (config["horizon"], final_budget) != (1000, 3000):
                raise ValueError(f"Episode/snapshot protocol mismatch: {snapshot}")
            sources = payload.get("source_hashes", manifest.get("source_hashes"))
            if sources is None or (payload.get("source_hashes") is not None and sources != manifest["source_hashes"]):
                raise ValueError(f"Source manifest mismatch: {snapshot}")
            for name in CORE:
                if sources.get(name) != file_sha256(ROOT / name):
                    raise ValueError(f"Current core/physics source differs from checkpoint source: {name}")
            adapter_state = payload.get("adapter", {})
            transition_count = payload.get("transitions", adapter_state.get("transitions",
                adapter_state.get("counters", (None, 3000))[1]))
            if transition_count != 3000:
                raise ValueError(f"Nonfinal transition budget: {snapshot}")
            if payload.get("model") is not None and payload.get("model_hash"):
                if state_sha256(payload["model"]) != payload["model_hash"]:
                    raise ValueError(f"Saved model hash differs: {snapshot}")
            if payload.get("model") is not None and completion.get("final_model_hash"):
                if state_sha256(payload["model"]) != completion["final_model_hash"]:
                    raise ValueError(f"Completed model hash differs: {snapshot}")
            readback = payload.get("physical_readback")
            if readback:
                if abs(readback["actual"] / readback["nominal"] - 1.5) > 1e-10:
                    raise ValueError(f"Training physical readback differs: {snapshot}")
            else:
                # Historical Adam snapshots omit readback. Verify their saved
                # per-transition log, including the final transition.
                if method == "D-Adam":
                    with (snapshot.parent / "online_steps.csv").open(newline="") as stream:
                        logged = list(csv.DictReader(stream))
                else:
                    with (snapshot.parent / "training.jsonl").open() as stream:
                        logged = [json.loads(line) for line in stream]
                if len(logged) != 3000:
                    raise ValueError(f"Training transition log incomplete: {snapshot}")
                actuals = {float(row["actual_parameter"]) for row in logged}
                nominals = {float(row["nominal_parameter"]) for row in logged}
                if len(actuals) != 1 or len(nominals) != 1 or abs(next(iter(actuals)) / next(iter(nominals)) - 1.5) > 1e-10:
                    raise ValueError(f"Historical physical readback differs: {snapshot}")
                readback = dict(actual=next(iter(actuals)), nominal=next(iter(nominals)))
            discovered[key] = dict(method=method, training_parameter=parameter,
                training_severity=severity, adaptation_seed=seed, snapshot_transitions=3000,
                snapshot_path=str(snapshot.resolve()), snapshot_sha256=snapshot_sha,
                manifest_path=str(manifest_path.resolve()), manifest_sha256=file_sha256(manifest_path),
                nominal_model_sha256=nominal_sha, nominal_optimizer_sha256=optimizer_sha,
                initial_model_hash=manifest.get("initial_model_hash", payload.get("initial_model_hash")),
                model_hash=payload.get("model_hash", completion.get("final_model_hash")), fixed_hash=payload.get("fixed_hash"),
                predictor_optimizer_state_hash=state_sha256(adapter_state.get("optimizer", adapter_state.get("dynamics_optimizer"))),
                critic_optimizer_state_hash=state_sha256(adapter_state["q_optimizer"]) if "q_optimizer" in adapter_state else None,
                predictor_optimizer_steps=payload.get("predictor_optimizer_steps",
                    adapter_state.get("dynamics_steps", adapter_state.get("counters", (0, 0, 0, None))[3])),
                critic_optimizer_steps=payload.get("critic_optimizer_steps", adapter_state.get("q_steps", 0)),
                source_revision=manifest.get("source_revision", ""),
                source_hashes_sha256=hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
                training_actual_parameter=readback.get("actual") if readback else None,
                training_nominal_parameter=readback.get("nominal") if readback else None,
                physical_readback_source="snapshot" if payload.get("physical_readback") else "historical_transition_log")
    expected = {(m, p, s) for m in METHOD_ROOTS for p in PARAMETERS for s in ADAPTATION_SEEDS}
    if set(discovered) != expected:
        raise ValueError(f"Checkpoint coverage missing={expected-set(discovered)} extra={set(discovered)-expected}")
    return nominal_sha, optimizer_sha, [discovered[key] for key in sorted(discovered)]


def frozen_reference(results, nominal_sha):
    frozen = results / "physical-severity-750k-v1/frozen"
    if json.loads((frozen / "completion.json").read_text())["status"] != "PASS":
        raise ValueError("Historical Frozen reference incomplete")
    index_path = frozen / "dataset_index.json"
    entries = json.loads(index_path.read_text())
    relevant = [entry for entry in entries if entry["condition"]["parameter"] in PARAMETERS
                and float(entry["condition"]["severity"]) in (1., 1.25, 1.5, 2.)]
    keys = {(entry["condition"]["parameter"], float(entry["condition"]["severity"]), entry["seed"])
            for entry in relevant}
    expected = {(p, k, seed) for p in PARAMETERS for k in (1., 1.25, 1.5, 2.)
                for seed in range(43000001, 43000021)}
    if keys != expected or len(relevant) != len(expected):
        raise ValueError("Frozen condition/evaluation-seed coverage differs")
    for entry in relevant:
        if entry["source"] != "closed_loop_frozen" or entry["condition"]["schedule"] != "fixed":
            raise ValueError("Frozen source protocol differs")
        if file_sha256(frozen / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Frozen bank changed: {entry['file']}")
    episode_path = frozen / "episodes.csv"
    with episode_path.open(newline="") as stream:
        episode_rows = list(csv.DictReader(stream))
    observed = {(row["parameter"], float(row["severity"]), int(row["seed"])) for row in episode_rows}
    if not expected <= observed:
        raise ValueError("Frozen episode-return coverage differs")
    return dict(method="Frozen", nominal_model_sha256=nominal_sha,
        bank_index_sha256=file_sha256(index_path), episodes_sha256=file_sha256(episode_path),
        registered_banks=len(relevant), registered_episodes=len(expected),
        evaluation_seeds=list(range(43000001, 43000021)),
        note="Nominal x1.0 is the same physical environment under both family labels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/nsgym")
    parser.add_argument("--output", type=Path, required=True, help="New versioned evaluation root")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite output root")
    nominal_sha, optimizer_sha, rows = inventory(args.results)
    frozen = frozen_reference(args.results, nominal_sha)
    args.output.mkdir(parents=True)
    with (args.output / "checkpoint_inventory.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    contract = dict(training_severity=1.5, parameters=PARAMETERS,
        evaluation_severities=[1., 1.25, 1.5, 2.], adaptation_seeds=ADAPTATION_SEEDS,
        pilot_evaluation_seeds=list(range(43000001, 43000004)),
        full_evaluation_seeds=list(range(43000001, 43000021)),
        native_mpc=dict(horizon=3, num_samples=512, iterations=6, num_elites=64),
        nominal_duplicate="x1.0 is one physical environment, repeated only as a within-family descriptive condition",
        q_estimand="all-head online Q mean vs unbootstrapped replanning MPC return-to-go; policy target mismatch",
        no_training=True)
    (args.output / "evaluation_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    (args.output / "frozen_reference.json").write_text(json.dumps(frozen, indent=2) + "\n")
    (args.output / "manifest.json").write_text(json.dumps(dict(gate_A="PASS", gate_D="NOT_RUN",
        gate_E="NOT_RUN", gate_F="NOT_RUN", checkpoint_count=len(rows),
        nominal_model_sha256=nominal_sha, nominal_optimizer_sha256=optimizer_sha,
        inventory_sha256=file_sha256(args.output / "checkpoint_inventory.csv"),
        frozen_reference_sha256=file_sha256(args.output / "frozen_reference.json")), indent=2) + "\n")
    print(f"PASS: {len(rows)} final adaptive checkpoints inventoried at {args.output}")


if __name__ == "__main__":
    main()

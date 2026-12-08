#!/usr/bin/env python3
"""Audit and evaluate final checkpoints on matched frozen-policy banks.

This command never constructs a simulator or updates an optimizer. Run `audit`
locally or on a server; run `evaluate` with the original CUDA TD-MPC2 runtime.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))

from research.dynamics_shift.cross_prediction_reward import (  # noqa: E402
    FAMILIES, SEVERITIES, audit_inputs, architecture_audit, evaluate_bank,
    load_bank, sha256,
)

DEFAULT_CROSS = ROOT / "results/nsgym/cross-dynamics-value-sharpness-sbatch-v1"
DEFAULT_BANK = ROOT / "results/nsgym/physical-severity-750k-v1/frozen"
DEFAULT_NOMINAL = ROOT / "results/nsgym/nominal-server4-20261108-nohup-01/checkpoint-000750000"
DEFAULT_OUTPUT = ROOT / "results/nsgym/cross-dynamics-prediction-reward-control-v1"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def identity(row: dict) -> str:
    if row["method"] == "Frozen":
        return "frozen"
    return f"{row['method'].lower()}-{row['training_parameter']}-seed{row['adaptation_seed']}"


def expected_models(inventory: list[dict], nominal: Path) -> list[dict]:
    frozen = {"method": "Frozen", "training_parameter": "nominal",
              "training_severity": "1.0", "adaptation_seed": "",
              "snapshot_sha256": sha256(nominal / "model.pt"),
              "local_snapshot_path": str(nominal / "model.pt")}
    return [frozen, *sorted(inventory, key=lambda r: (
        r["training_parameter"], r["method"], int(r["adaptation_seed"])))]


def control_rows(cross: Path, bank_dir: Path) -> list[dict]:
    """Reuse only within-family control evaluations; never invent cross-family return."""
    contract = json.loads((cross / "evaluation_contract.json").read_text())
    root_manifest = json.loads((cross / "manifest.json").read_text())
    frozen_reference = json.loads((cross / "frozen_reference.json").read_text())
    if (root_manifest.get("gate_E") != "PASS" or
            root_manifest.get("cross_return_analysis") != "PASS" or
            frozen_reference.get("bank_index_sha256") != sha256(bank_dir / "dataset_index.json") or
            contract.get("full_evaluation_seeds") != list(range(43000001, 43000021)) or
            contract.get("native_mpc") != {"horizon": 3, "num_samples": 512,
                                          "iterations": 6, "num_elites": 64}):
        raise ValueError("Control/Frozen planner or seed provenance differs")
    frozen_source = {(row["parameter"], float(row["severity"]), int(row["seed"])): row
                     for row in read_csv(bank_dir / "episodes.csv")}
    adapted = []
    for row in read_csv(cross / "analysis/full/raw_episode_returns.csv"):
        frozen_key = (row["training_parameter"], float(row["evaluation_severity"]),
                      int(row["evaluation_seed"]))
        source = frozen_source.get(frozen_key)
        if source is None or abs(float(source["episode_return"]) - float(row["frozen_return"])) > 1e-6:
            raise ValueError(f"Adapted/Frozen return bank differs: {frozen_key}")
        adapted.append({
            "method": row["method"], "training_family": row["training_parameter"],
            "training_severity": row["training_severity"],
            "adaptation_seed": row["adaptation_seed"],
            "evaluation_family": row["training_parameter"],
            "evaluation_severity": row["evaluation_severity"],
            "evaluation_seed": row["evaluation_seed"],
            "episode_return": row["episode_return"],
            "frozen_return": row["frozen_return"],
            "frozen_relative_gain": row["frozen_relative_gain"],
            "control_status": "REUSED_VERIFIED",
        })
    frozen = []
    for row in read_csv(bank_dir / "episodes.csv"):
        if row["parameter"] not in FAMILIES or float(row["severity"]) not in SEVERITIES:
            continue
        frozen.append({"method": "Frozen", "training_family": "nominal",
                       "training_severity": "1.0", "adaptation_seed": "",
                       "evaluation_family": row["parameter"],
                       "evaluation_severity": row["severity"],
                       "evaluation_seed": row["seed"],
                       "episode_return": row["episode_return"],
                       "frozen_return": row["episode_return"],
                       "frozen_relative_gain": 0.0,
                       "control_status": "REUSED_VERIFIED"})
    if len(adapted) != 1920 or len(frozen) != 160:
        raise ValueError("Existing control return coverage differs")
    return [*frozen, *adapted]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit(args) -> None:
    if args.output.exists():
        raise FileExistsError(f"New versioned output directory already exists: {args.output}")
    inventory, banks, result = audit_inputs(ROOT, args.cross_root, args.bank_dir,
                                            args.nominal_checkpoint)
    architecture_audit(inventory, args.nominal_checkpoint)
    result["architecture_compatibility"] = "PASS"
    controls = control_rows(args.cross_root, args.bank_dir)
    models = expected_models(inventory, args.nominal_checkpoint)
    coverage = []
    for model in models:
        for bank in banks:
            same_family = (model["method"] == "Frozen" or
                           model["training_parameter"] == bank["condition"]["parameter"])
            coverage.append({
                "method": model["method"],
                "training_family": model["training_parameter"],
                "adaptation_seed": model["adaptation_seed"],
                "evaluation_family": bank["condition"]["parameter"],
                "evaluation_severity": bank["condition"]["severity"],
                "evaluation_seed": bank["seed"],
                "prediction_status": "NOT_RUN", "reward_status": "NOT_RUN",
                "control_status": "REUSED_VERIFIED" if same_family else "NOT_EVALUATED",
            })
    if len(coverage) != 4000:
        raise ValueError("Expected 25 models x 160 banks")
    args.output.mkdir(parents=True)
    (args.output / "measurements").mkdir()
    write_csv(args.output / "checkpoint_inventory.csv", models,
              list(dict.fromkeys(k for row in models for k in row)))
    bank_rows = [dict(file=b["file"], sha256=b["sha256"], seed=b["seed"],
                      evaluation_family=b["condition"]["parameter"],
                      evaluation_severity=b["condition"]["severity"],
                      transitions=b["transitions"], h3_windows=b["h3_windows"],
                      source=b["source"]) for b in banks]
    write_csv(args.output / "bank_inventory.csv", bank_rows, list(bank_rows[0]))
    write_csv(args.output / "evaluation_coverage.csv", coverage, list(coverage[0]))
    write_csv(args.output / "raw_control_reused.csv", controls, list(controls[0]))
    result.update({"overall_status": "PARTIAL", "prediction_status": "NOT_RUN",
                   "reward_status": "NOT_RUN", "control_status": "REUSED_VERIFIED",
                   "expected_model_bank_rows": 4000,
                   "reused_control_rows": len(controls),
                   "source_cross_root": str(args.cross_root),
                   "source_bank_dir": str(args.bank_dir),
                   "source_nominal_checkpoint": str(args.nominal_checkpoint),
                   "checkpoint_source_revisions": sorted({r["source_revision"] for r in inventory}),
                   "evaluation_source_sha256": {str(path.relative_to(ROOT)): sha256(path)
                       for path in (Path(__file__),
                           ROOT / "experiments/nsgym/scripts/analyze_cross_prediction_reward.py",
                           ROOT / "experiments/nsgym/scripts/run_cross_prediction_reward_server.sh",
                           ROOT / "tdmpc2/research/dynamics_shift/cross_prediction_reward.py",
                           ROOT / "tdmpc2/research/dynamics_shift/checkpoint_control_runner.py",
                           ROOT / "tdmpc2/research/dynamics_shift/prediction_metrics.py",
                           ROOT / "tdmpc2/common/world_model.py",
                           ROOT / "tdmpc2/common/math.py")},
                   "no_training": True, "no_simulator_execution": True,
                   "commands": {"audit": "python experiments/nsgym/scripts/run_cross_prediction_reward.py audit",
                                "evaluate": "python experiments/nsgym/scripts/run_cross_prediction_reward.py evaluate"}})
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS audit: {len(models)} checkpoints x {len(banks)} banks; {len(controls)} control rows")


def evaluate(args) -> None:
    if not (args.output / "manifest.json").is_file():
        raise FileNotFoundError("Run audit first")
    manifest = json.loads((args.output / "manifest.json").read_text())
    if (manifest["inventory_sha256"] != sha256(args.cross_root / "checkpoint_inventory.csv") or
            manifest["bank_index_sha256"] != sha256(args.bank_dir / "dataset_index.json")):
        raise ValueError("Audited input hashes have changed")
    for relative, expected in manifest.get("evaluation_source_sha256", {}).items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Evaluation source changed since audit: {relative}")
    from research.dynamics_shift.checkpoint_control_runner import load_agent, _state_digest

    models = read_csv(args.output / "checkpoint_inventory.csv")
    if args.model_index is not None and not (0 <= args.model_index < len(models)):
        raise ValueError(f"model-index must be 0..{len(models) - 1}")
    bank_index = read_csv(args.output / "bank_inventory.csv")
    banks = []
    for row in bank_index:
        record = {"file": row["file"], "sha256": row["sha256"],
                  "seed": int(row["seed"]),
                  "condition": {"parameter": row["evaluation_family"],
                                "severity": float(row["evaluation_severity"])}}
        banks.append((row, load_bank(args.bank_dir, record)))
    for index, model in enumerate(models):
        if args.model_index is not None and index != args.model_index:
            continue
        name = identity(model)
        result_path = args.output / "measurements" / f"{name}.csv"
        done_path = args.output / "measurements" / f"{name}.json"
        if done_path.exists():
            done = json.loads(done_path.read_text())
            if (done.get("status") != "PASS" or not result_path.exists() or
                    done["result_sha256"] != sha256(result_path) or
                    done["snapshot_sha256"] != model["snapshot_sha256"]):
                raise ValueError(f"Invalid completed measurement: {name}")
            print(f"SKIP PASS {name}", flush=True)
            continue
        if result_path.exists():
            orphan = read_csv(result_path)
            expected = {(r["evaluation_family"], float(r["evaluation_severity"]),
                         int(r["seed"])): r["sha256"] for r in bank_index}
            seen = {(r["evaluation_family"], float(r["evaluation_severity"]),
                     int(r["evaluation_seed"])) for r in orphan}
            if (len(orphan) != 160 or len(seen) != 160 or any(
                    r["checkpoint_sha256"] != model["snapshot_sha256"] or
                    expected.get((r["evaluation_family"], float(r["evaluation_severity"]),
                                  int(r["evaluation_seed"]))) != r["bank_sha256"]
                    for r in orphan)):
                raise ValueError(f"Incomplete orphan measurement: {result_path}")
            done_path.write_text(json.dumps({"status": "PASS", "method": model["method"],
                                             "snapshot_sha256": model["snapshot_sha256"],
                                             "result_sha256": sha256(result_path),
                                             "rows": 160, "recovered_after_interruption": True,
                                             "optimizer_steps": 0, "simulator_steps": 0}, indent=2) + "\n")
            print(f"RECOVER PASS {name}", flush=True)
            continue
        started = time.perf_counter()
        print(f"START {index + 1}/{len(models)} {name}", flush=True)
        agent = load_agent(Path(model["local_snapshot_path"]), args.nominal_checkpoint)
        before = _state_digest(agent.model.state_dict())
        rows = []
        for bank_row, bank in banks:
            metrics = evaluate_bank(agent.model, agent.cfg, bank,
                                    batch_size=args.batch_size)
            rows.append({"method": model["method"],
                         "training_family": model["training_parameter"],
                         "training_severity": model["training_severity"],
                         "adaptation_seed": model["adaptation_seed"],
                         "evaluation_family": bank_row["evaluation_family"],
                         "evaluation_severity": bank_row["evaluation_severity"],
                         "evaluation_seed": bank_row["seed"],
                         "checkpoint_sha256": model["snapshot_sha256"],
                         "bank_sha256": bank_row["sha256"],
                         **metrics})
        if len(rows) != 160 or _state_digest(agent.model.state_dict()) != before:
            raise ValueError(f"Evaluation changed model or omitted banks: {name}")
        temporary = result_path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, result_path)
        done_path.write_text(json.dumps({"status": "PASS", "method": model["method"],
                                         "snapshot_sha256": model["snapshot_sha256"],
                                         "result_sha256": sha256(result_path),
                                         "rows": len(rows),
                                         "runtime_seconds": time.perf_counter() - started,
                                         "optimizer_steps": 0,
                                         "simulator_steps": 0}, indent=2) + "\n")
        print(f"PASS {name} {len(rows)} banks", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "evaluate"))
    parser.add_argument("--cross-root", type=Path, default=DEFAULT_CROSS)
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--nominal-checkpoint", type=Path, default=DEFAULT_NOMINAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-index", type=int)
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()
    args.cross_root = args.cross_root.resolve()
    args.bank_dir = args.bank_dir.resolve()
    args.nominal_checkpoint = args.nominal_checkpoint.resolve()
    args.output = args.output.resolve()
    if args.phase == "audit":
        audit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

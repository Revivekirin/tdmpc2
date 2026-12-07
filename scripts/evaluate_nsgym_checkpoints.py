#!/usr/bin/env python3
"""Plan or run selected NS-Gym checkpoint evaluation jobs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from research.dynamics_shift.evaluation_plan import load_inventory, load_protocol, make_plan
from research.dynamics_shift.evaluation_aggregation import (
    paired_method_differences, summarize_control, summarize_prediction,
)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        if not rows:
            stream.write("")
            return
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metrics", default="control")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--nominal-checkpoint", type=Path)
    parser.add_argument("--bank-dir", type=Path)
    parser.add_argument("--run-prefix", action="append",
                        help="Override run_prefixes from the protocol; repeat to select cohorts.")
    parser.add_argument("--method", action="append", help="Override method selection.")
    parser.add_argument("--adaptation-seed", action="append", type=int)
    parser.add_argument("--snapshot-budget", action="append", type=int)
    parser.add_argument("--evaluation-seed", action="append", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    metrics = args.metrics.split(",")
    if not args.dry_run and (not set(metrics) <= {"control", "prediction"} or args.device != "cuda"):
        parser.error("Execution currently supports control,prediction on CUDA only")
    if not args.dry_run and not args.nominal_checkpoint:
        parser.error("Execution requires --nominal-checkpoint")
    if "prediction" in metrics and not args.bank_dir:
        parser.error("Prediction requires --bank-dir")
    if args.nominal_checkpoint and not all(
            (args.nominal_checkpoint / name).is_file()
            for name in ("model.pt", "optimizers.pt", "metadata.json")):
        parser.error("Nominal checkpoint needs model.pt, optimizers.pt, metadata.json")
    nominal_sha = None
    if args.nominal_checkpoint and not args.dry_run:
        from research.dynamics_shift.checkpoint_audit import sha256
        nominal_metadata = json.loads((args.nominal_checkpoint / "metadata.json").read_text())
        nominal_sha = nominal_metadata["model_sha256"]
        if sha256(args.nominal_checkpoint / "model.pt") != nominal_sha:
            parser.error("Nominal checkpoint hash differs from metadata")
    if args.output_dir.exists() and not args.resume:
        parser.error(f"Output already exists: {args.output_dir}")
    if args.resume and not args.output_dir.is_dir():
        parser.error("--resume requires an existing output directory")
    inventory = load_inventory(args.inventory)
    protocol = load_protocol(args.config)
    protocol.setdefault("selection", {})
    for argument, field in (("run_prefix", "run_prefixes"), ("method", "methods"),
                            ("adaptation_seed", "adaptation_seeds"),
                            ("snapshot_budget", "snapshot_budgets")):
        value = getattr(args, argument)
        if value is not None:
            protocol["selection"][field] = value
    if args.evaluation_seed is not None:
        if len(set(args.evaluation_seed)) != len(args.evaluation_seed):
            parser.error("Evaluation seeds must be unique")
        protocol["evaluation"]["evaluation_seeds"] = args.evaluation_seed
    plan = make_plan(inventory, protocol, metrics, bank_dir=args.bank_dir)
    if args.resume:
        previous = json.loads((args.output_dir / "evaluation_plan.json").read_text())
        if [row["job_id"] for row in previous["jobs"]] != [row["job_id"] for row in plan["jobs"]]:
            parser.error("Resume plan identity changed")
        reference = json.loads((args.output_dir / "audit_reference.json").read_text())
        if reference.get("inventory_sha256") != hashlib.sha256(args.inventory.read_bytes()).hexdigest():
            parser.error("Resume inventory hash changed")
        manifest = json.loads((args.output_dir / "manifest.json").read_text())
        if manifest.get("nominal_checkpoint_sha256") != nominal_sha:
            parser.error("Resume nominal checkpoint identity changed")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(args.output_dir / "evaluation_plan.json", plan)
        write_json(args.output_dir / "evaluation_protocol.json", protocol)
        write_json(args.output_dir / "manifest.json", dict(
            schema_version=1, source_revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            evaluation_cli_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            protocol_sha256=plan["protocol_sha256"], device=args.device,
            nominal_checkpoint_sha256=nominal_sha,
            execution="NOT_RUN" if args.dry_run else "SELECTED_EVALUATION"))
        write_json(args.output_dir / "audit_reference.json",
                   dict(inventory=str(args.inventory.resolve()),
                        inventory_sha256=hashlib.sha256(args.inventory.read_bytes()).hexdigest()))
    print(json.dumps({key: plan[key] for key in
                      ("checkpoint_count", "job_count", "estimated_episodes",
                       "estimated_control_transitions")}, indent=2))
    if args.dry_run:
        return 0
    from research.dynamics_shift.checkpoint_control_runner import control_job, prediction_job
    from research.dynamics_shift.checkpoint_audit import sha256
    by_id = {row["checkpoint_id"]: row for row in inventory}
    statuses = {}
    records = []
    verified_checkpoints = set()
    changed_checkpoints = set()
    for job in plan["jobs"]:
        source = by_id[job["checkpoint_id"]]
        comparison_group = protocol.get("selection", {}).get("comparison_group") or job["checkpoint_id"]
        if job["checkpoint_id"] not in verified_checkpoints | changed_checkpoints:
            if sha256(Path(job["checkpoint_path"])) != source["checkpoint_sha256"]:
                changed_checkpoints.add(job["checkpoint_id"])
            else:
                verified_checkpoints.add(job["checkpoint_id"])
        if job["checkpoint_id"] in changed_checkpoints:
            statuses[job["job_id"]] = dict(status="FAIL", reason="CHECKPOINT_HASH_CHANGED")
            write_json(args.output_dir / "execution_status.json", statuses)
            continue
        if source["parent_checkpoint_sha256"] not in (None, nominal_sha):
            statuses[job["job_id"]] = dict(status="SKIPPED",
                                           reason="NOMINAL_PARENT_MISMATCH")
            write_json(args.output_dir / "execution_status.json", statuses)
            continue
        if job["metric"] == "prediction" and (
                job["bank_reference_checkpoint_sha256"] != nominal_sha):
            statuses[job["job_id"]] = dict(status="SKIPPED",
                                           reason="BANK_NOMINAL_REFERENCE_MISMATCH")
            write_json(args.output_dir / "execution_status.json", statuses)
            continue
        if source["parent_checkpoint_sha256"] is None and Path(job["checkpoint_path"]).resolve() != (
                args.nominal_checkpoint / "model.pt").resolve():
            statuses[job["job_id"]] = dict(status="UNVERIFIED",
                                           reason="NOMINAL_PARENT_UNKNOWN")
            write_json(args.output_dir / "execution_status.json", statuses)
            continue
        path = args.output_dir / "raw" / job["metric"] / (job["job_id"] + ".json")
        if path.exists():
            result = json.loads(path.read_text())
            if result.get("job_id") != job["job_id"] or result.get("checkpoint_id") != job["checkpoint_id"]:
                raise ValueError("Resume record identity mismatch")
        else:
            try:
                if job["metric"] == "control":
                    result = control_job(
                        job, args.nominal_checkpoint,
                        horizon=protocol["evaluation"]["episode_horizon"],
                        discount=float(protocol["evaluation"]["discount"]),
                        deterministic=bool(protocol["evaluation"]["deterministic"]))
                else:
                    settings = protocol.get("prediction", {})
                    result = prediction_job(job, args.nominal_checkpoint,
                                            horizons=settings.get("horizons", [1, 3]),
                                            start_stride=settings.get("start_stride", 100))
                write_json(path, result)
            except Exception as exc:
                statuses[job["job_id"]] = dict(status="FAIL", error=repr(exc))
                write_json(args.output_dir / "execution_status.json", statuses)
                continue
        if job["metric"] == "prediction":
            statuses[job["job_id"]] = dict(status="PASS", path=str(path))
            write_json(args.output_dir / "execution_status.json", statuses)
            continue
        records.append(dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                            comparison_group=comparison_group,
                            method=source["method"], shift_parameter=source["shift_parameter"],
                            shift_value=source["shift_value"],
                            adaptation_seed=source["adaptation_seed"],
                            environment_steps=source["environment_steps"],
                            evaluation_environment=json.dumps(job["environment"], sort_keys=True),
                            evaluation_seed=result["evaluation_seed"],
                            episode_return=result["episode_return"],
                            discounted_return=result["discounted_return"],
                            episode_length=result["episode_length"],
                            terminated=result["terminated"], truncated=result["truncated"],
                            physical_parameter_actual=result.get("physical_parameter_actual"),
                            physical_parameter_nominal=result.get("physical_parameter_nominal")))
        statuses[job["job_id"]] = dict(status="PASS", path=str(path))
        write_json(args.output_dir / "execution_status.json", statuses)
    write_csv(args.output_dir / "tables/control_episodes.csv", records)
    write_csv(args.output_dir / "tables/control_summary.csv", summarize_control(records))
    methods = sorted({row["method"] for row in records})
    paired = [row for index, first in enumerate(methods)
              for second in methods[index + 1:]
              for row in paired_method_differences(records, first, second)]
    write_csv(args.output_dir / "tables/paired_comparisons.csv", paired)
    prediction_rows = []
    for job in plan["jobs"]:
        if job["metric"] != "prediction" or statuses.get(job["job_id"], {}).get("status") != "PASS":
            continue
        payload = json.loads((args.output_dir / "raw/prediction" / (job["job_id"] + ".json")).read_text())
        source = by_id[job["checkpoint_id"]]
        prediction_rows.extend(dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                                    comparison_group=(
                                        protocol.get("selection", {}).get("comparison_group")
                                        or job["checkpoint_id"]),
                                    method=source["method"], adaptation_seed=source["adaptation_seed"],
                                    shift_parameter=source["shift_parameter"],
                                    shift_value=source["shift_value"],
                                    environment_steps=source["environment_steps"],
                                    bank_sha256=job["bank_sha256"], bank_seed=job["evaluation_seed"],
                                    bank_condition=json.dumps(job["environment"], sort_keys=True),
                                    **item) for item in payload["metrics"])
    write_csv(args.output_dir / "tables/prediction_metrics.csv", prediction_rows)
    write_csv(args.output_dir / "tables/prediction_summary.csv",
              summarize_prediction(prediction_rows))
    return 0 if all(row["status"] == "PASS" for row in statuses.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

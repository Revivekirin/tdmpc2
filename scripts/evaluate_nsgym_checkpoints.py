#!/usr/bin/env python3
"""Plan or run selected NS-Gym checkpoint evaluation jobs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
from research.dynamics_shift.evaluation_plan import load_inventory, load_protocol, make_plan
from research.dynamics_shift.evaluation_aggregation import (
    paired_method_differences, summarize_control, summarize_prediction,
)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent,
                                     prefix=".partial-", suffix=".json",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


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
    parser.add_argument("--catalog", type=Path,
                        help="Validated cohort_checkpoints.csv for exact checkpoint selection.")
    parser.add_argument("--reuse-from", type=Path,
                        help="Reuse exact PASS control/prediction jobs from an existing evaluation.")
    parser.add_argument("--catalog-label", action="append",
                        help="With --catalog, select only these cohort labels; repeat as needed.")
    parser.add_argument("--run-method-label", action="store_true",
                        help="For M03 paths, label each method by the second run-id segment.")
    parser.add_argument("--comparison-group",
                        help="Shared comparison group for the selected experiment and condition.")
    parser.add_argument("--final-only", action="store_true",
                        help="With --catalog, select the largest saved budget in each cohort label.")
    parser.add_argument("--run-prefix", action="append",
                        help="Override run_prefixes from the protocol; repeat to select cohorts.")
    parser.add_argument("--method", action="append", help="Override method selection.")
    parser.add_argument("--adaptation-seed", action="append", type=int)
    parser.add_argument("--snapshot-budget", action="append", type=int)
    parser.add_argument("--evaluation-seed", action="append", type=int)
    parser.add_argument("--bank-seed", action="append", type=int,
                        help="Restrict fixed-bank prediction or geometry jobs to these seeds.")
    parser.add_argument("--bank-parameter", action="append",
                        help="Restrict prediction or geometry bank to a physical parameter.")
    parser.add_argument("--bank-severity", action="append", type=float,
                        help="Restrict prediction or geometry bank to a physical ratio.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--geometry-radii", type=float, action="append",
                        help="Evaluation radius for dynamics geometry; repeat as needed.")
    parser.add_argument("--geometry-directions", type=int, default=4)
    parser.add_argument("--geometry-lanczos-iterations", type=int, default=3)
    args = parser.parse_args()
    if args.final_only and not args.catalog:
        parser.error("--final-only requires --catalog")
    if args.catalog_label and not args.catalog:
        parser.error("--catalog-label requires --catalog")
    if args.catalog and any((args.run_prefix, args.method, args.adaptation_seed,
                             args.snapshot_budget)):
        parser.error("--catalog cannot be combined with run/method/seed/budget overrides")
    metrics = args.metrics.split(",")
    if not args.dry_run and (not set(metrics) <= {"control", "prediction", "geometry"} or args.device != "cuda"):
        parser.error("Execution currently supports control,prediction,geometry on CUDA only")
    if not args.dry_run and not args.nominal_checkpoint:
        parser.error("Execution requires --nominal-checkpoint")
    if set(metrics) & {"prediction", "geometry"} and not args.bank_dir:
        parser.error("Prediction and geometry require --bank-dir")
    if "geometry" in metrics and (args.geometry_directions < 1 or
            args.geometry_lanczos_iterations < 1 or
            any(radius < 0 for radius in (args.geometry_radii or [0.0001]))):
        parser.error("Geometry search settings must be nonnegative with positive budgets")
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
    if args.run_method_label:
        for row in inventory:
            segments = str(row.get("run_id", "")).split("/")
            if len(segments) > 1:
                row["catalog_label"] = segments[1]
    protocol = load_protocol(args.config)
    protocol.setdefault("selection", {})
    if args.comparison_group:
        protocol["selection"]["comparison_group"] = args.comparison_group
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
    if args.bank_seed is not None:
        protocol["selection"]["bank_seeds"] = args.bank_seed
    if args.bank_parameter is not None:
        protocol["selection"]["bank_parameters"] = args.bank_parameter
    if args.bank_severity is not None:
        protocol["selection"]["bank_severities"] = args.bank_severity
    if args.catalog:
        catalog_manifest = json.loads((args.catalog.parent / "manifest.json").read_text())
        if catalog_manifest.get("inventory_sha256") != hashlib.sha256(args.inventory.read_bytes()).hexdigest():
            parser.error("Catalog inventory SHA-256 differs from --inventory")
        with args.catalog.open(newline="") as stream:
            catalog_rows = list(csv.DictReader(stream))
        if args.catalog_label:
            catalog_rows = [row for row in catalog_rows if row["label"] in args.catalog_label]
        if not catalog_rows:
            parser.error("Catalog has no checkpoints")
        if args.final_only:
            final = {}
            for row in catalog_rows:
                label = row["label"]
                budget = int(row["environment_steps"])
                if label not in final or budget > int(final[label]["environment_steps"]):
                    final[label] = row
                elif budget == int(final[label]["environment_steps"]):
                    parser.error("Catalog has duplicate final budget for " + label)
            catalog_rows = list(final.values())
        invalid = [row["label"] for row in catalog_rows
                   if row.get("catalog_load_status") != "PASS"]
        if invalid:
            parser.error("Catalog selection requires load PASS: " + ", ".join(invalid))
        labels = {row["checkpoint_id"]: row["label"] for row in catalog_rows}
        if len(labels) != len(catalog_rows):
            parser.error("Catalog repeats a checkpoint identity")
        by_id = {row["checkpoint_id"]: row for row in inventory}
        if set(labels) - by_id.keys():
            parser.error("Catalog checkpoint identity is absent from inventory")
        for row in catalog_rows:
            if by_id[row["checkpoint_id"]]["checkpoint_sha256"] != row["checkpoint_sha256"]:
                parser.error("Catalog checkpoint SHA-256 differs from inventory")
        for row in inventory:
            if row["checkpoint_id"] in labels:
                row["catalog_label"] = labels[row["checkpoint_id"]]
                row["evaluation_eligibility"] = "ELIGIBLE"
        preserved = {key: protocol["selection"].get(key)
                     for key in ("comparison_group", "bank_seeds", "bank_parameters", "bank_severities")}
        protocol["selection"] = {key: value for key, value in preserved.items() if value is not None}
        protocol["selection"]["checkpoint_ids"] = sorted(labels)
        protocol["selection"]["catalog_sha256"] = hashlib.sha256(args.catalog.read_bytes()).hexdigest()
    if "geometry" in metrics:
        protocol["geometry"] = dict(radii=args.geometry_radii or [0.0001],
                                    directions=args.geometry_directions,
                                    lanczos_iterations=args.geometry_lanczos_iterations,
                                    parameter_scope="_dynamics", loss="fixed_bank_h1_latent_mse")
    plan = make_plan(inventory, protocol, metrics, bank_dir=args.bank_dir)
    if plan["checkpoint_count"] == 0:
        parser.error("No eligible checkpoints match the selected run, method, seed, budget, and environment")
    reusable = {}
    reuse_plan_sha = None
    if args.reuse_from and not args.dry_run:
        from research.dynamics_shift.evaluation_reuse import reusable_results
        reusable = reusable_results(args.reuse_from, plan["jobs"], protocol, nominal_sha)
        reuse_plan_sha = hashlib.sha256((args.reuse_from / "evaluation_plan.json").read_bytes()).hexdigest()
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
        if manifest.get("reuse_source_plan_sha256") != reuse_plan_sha:
            parser.error("Resume reuse-source plan identity changed")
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
            reuse_source_plan_sha256=reuse_plan_sha,
            execution="NOT_RUN" if args.dry_run else "SELECTED_EVALUATION"))
        write_json(args.output_dir / "audit_reference.json",
                   dict(inventory=str(args.inventory.resolve()),
                        inventory_sha256=hashlib.sha256(args.inventory.read_bytes()).hexdigest()))
    print(json.dumps({key: plan[key] for key in
                      ("checkpoint_count", "job_count", "estimated_episodes",
                       "estimated_control_transitions")}, indent=2))
    if args.dry_run:
        return 0
    from research.dynamics_shift.checkpoint_control_runner import control_job, prediction_job, geometry_job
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
        if job["metric"] in ("prediction", "geometry") and (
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
        result = None
        if path.exists():
            try:
                result = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                result = None
            if result is not None and not isinstance(result, dict):
                result = None
            if result is not None and (result.get("job_id") != job["job_id"] or
                                       result.get("checkpoint_id") != job["checkpoint_id"]):
                raise ValueError("Resume record identity mismatch")
        if result is None:
            try:
                if job["job_id"] in reusable:
                    result = reusable[job["job_id"]]
                elif job["metric"] == "control":
                    result = control_job(
                        job, args.nominal_checkpoint,
                        horizon=protocol["evaluation"]["episode_horizon"],
                        discount=float(protocol["evaluation"]["discount"]),
                        deterministic=bool(protocol["evaluation"]["deterministic"]))
                elif job["metric"] == "prediction":
                    settings = protocol.get("prediction", {})
                    result = prediction_job(job, args.nominal_checkpoint,
                                            horizons=settings.get("horizons", [1, 3]),
                                            start_stride=settings.get("start_stride", 100))
                else:
                    result = geometry_job(job, args.nominal_checkpoint, **dict(
                        radii=protocol["geometry"]["radii"],
                        directions=protocol["geometry"]["directions"],
                        lanczos_iterations=protocol["geometry"]["lanczos_iterations"]))
                write_json(path, result)
            except Exception as exc:
                statuses[job["job_id"]] = dict(status="FAIL", error=repr(exc))
                write_json(args.output_dir / "execution_status.json", statuses)
                continue
        if job["metric"] in ("prediction", "geometry"):
            statuses[job["job_id"]] = dict(status="PASS", path=str(path))
            write_json(args.output_dir / "execution_status.json", statuses)
            continue
        records.append(dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                            comparison_group=comparison_group,
                            method=source.get("catalog_label", source["method"]), shift_parameter=source["shift_parameter"],
                            shift_value=source["shift_value"],
                            adaptation_seed=source["adaptation_seed"],
                            environment_steps=source["environment_steps"],
                            optimizer_steps=source.get("dynamics_optimizer_steps"),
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
                                    method=source.get("catalog_label", source["method"]), adaptation_seed=source["adaptation_seed"],
                                    shift_parameter=source["shift_parameter"],
                                    shift_value=source["shift_value"],
                                    environment_steps=source["environment_steps"],
                                    optimizer_steps=source.get("dynamics_optimizer_steps"),
                                    bank_sha256=job["bank_sha256"], bank_seed=job["evaluation_seed"],
                                    bank_condition=json.dumps(job["environment"], sort_keys=True),
                                    **item) for item in payload["metrics"])
    write_csv(args.output_dir / "tables/prediction_metrics.csv", prediction_rows)
    write_csv(args.output_dir / "tables/prediction_summary.csv",
              summarize_prediction(prediction_rows))
    geometry_rows = []
    for job in plan["jobs"]:
        if job["metric"] != "geometry" or statuses.get(job["job_id"], {}).get("status") != "PASS":
            continue
        payload = json.loads((args.output_dir / "raw/geometry" / (job["job_id"] + ".json")).read_text())
        source = by_id[job["checkpoint_id"]]
        geometry_rows.extend(dict(job_id=job["job_id"], checkpoint_id=job["checkpoint_id"],
                                  method=source.get("catalog_label", source["method"]), environment_steps=source["environment_steps"],
                                  adaptation_seed=source["adaptation_seed"],
                                  bank_sha256=job["bank_sha256"], bank_seed=job["evaluation_seed"],
                                  bank_condition=json.dumps(job["environment"], sort_keys=True),
                                  **row) for row in payload["metrics"])
    write_csv(args.output_dir / "tables/geometry_metrics.csv", geometry_rows)
    counts = {state: sum(row["status"] == state for row in statuses.values())
              for state in ("PASS", "FAIL", "SKIPPED", "UNVERIFIED")}
    print(json.dumps(dict(execution_status=counts,
                          status_file=str(args.output_dir / "execution_status.json")), indent=2))
    return 0 if all(row["status"] == "PASS" for row in statuses.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

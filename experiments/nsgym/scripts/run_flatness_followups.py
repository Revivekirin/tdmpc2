#!/usr/bin/env python3
"""E1 fixed-direction radius paths and E2 calibrated equal-loss control pairs."""

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))

import torch
from research.dynamics_shift.checkpoints import file_sha256, model_hashes, state_hash
from research.dynamics_shift.flatness import PredictorGeometry, predictor_perturbation
from research.dynamics_shift.flatness_evaluation import score_bank
from research.dynamics_shift.flatness_followups import (
    RADII, PATHS, MATCH_DIRECTIONS, SEEDS, bisect_match, fixed_bank_delta,
    intervention_hash, layer_norms, match_calibration, noncollapsed_ceiling,
    plan_hash, scaled_direction, validate_heldout_match, verified_prior, write_json,
)
from evaluate_flatness_control import _inputs, _control_banks, _episode, _local_source

FIELDS = ("study", "plan_sha256", "model", "checkpoint_sha256", "condition",
          "evaluation_seed", "direction", "radius", "actual_radius", "layer_scaled_norms",
          "source_perturbation_sha256", "perturbation_tensor_sha256",
          "prediction_bank_sha256", "fixed_bank_base_loss", "fixed_bank_perturbed_loss",
          "fixed_bank_loss_change", "episode_return", "baseline_return",
          "paired_delta_return", "episode_length", "initial_observation_sha256",
          "nominal_damping", "applied_damping", "terminated", "truncated",
          "mean_forward_velocity", "action_saturation", "status", "reused", "error")
FIELDS += ("row_sha256",)


def _row_hash(row):
    content = {k:"" if v is None else str(v) for k,v in row.items() if k != "row_sha256"}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sources(args):
    first, directions, models = _inputs(args.first_order_root, args.nominal,
                                        args.flatness_root)
    banks, bank_index_sha = _control_banks(args.bank_root)
    return first, directions, models, banks, bank_index_sha


def _prior(args, first, directions, models, banks, bank_index_sha):
    return verified_prior(args.prior_control, file_sha256(args.first_order_root / "completion.json"),
                          bank_index_sha,
                          {k: v.descriptor.source_sha256 for k, v in models.items()},
                          {(m, d): item[0]["tensor_sha256"] for m, values in directions.items()
                           for d, item in values.items()},
                          {(c, s): sha for (c, s), (_, sha) in banks.items()})


def _common_plan(args, kind, first, models, bank_index_sha, old):
    return dict(study=kind, protocol="HalfCheetah-v5 predictor-only fixed geometry",
        first_order_completion_sha256=file_sha256(args.first_order_root / "completion.json"),
        source_flatness_completion_sha256=first["source_flatness_completion_sha256"],
        prior_control_completion_sha256=file_sha256(args.prior_control / "completion.json"),
        prior_control_csv_sha256=old["csv_sha256"], bank_index_sha256=bank_index_sha,
        checkpoint_sha256={k:v.descriptor.source_sha256 for k,v in models.items()},
        evaluation_seeds=list(SEEDS), conditions=["nominal", "shifted"],
        source_script_sha256=file_sha256(Path(__file__)),
        geometry_path_source_sha256=file_sha256(
            ROOT / "tdmpc2/research/dynamics_shift/flatness_followups.py"),
        control_runtime_source_sha256=file_sha256(ROOT / "experiments/nsgym/scripts/evaluate_flatness_control.py"),
        report_source_sha256=file_sha256(ROOT / "tdmpc2/research/dynamics_shift/reporting/flatness_followups.py"))


def _load_plan(args, study):
    plan = json.loads((args.output / "plan.json").read_text())
    if plan["study"] != study or plan_hash({k:v for k,v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise ValueError("Study plan identity mismatch")
    if plan["source_script_sha256"] != file_sha256(Path(__file__)):
        raise ValueError("Study implementation changed after preparation")
    if (plan["control_runtime_source_sha256"] != file_sha256(
            ROOT / "experiments/nsgym/scripts/evaluate_flatness_control.py") or
            plan["geometry_path_source_sha256"] != file_sha256(
            ROOT / "tdmpc2/research/dynamics_shift/flatness_followups.py") or
            plan["report_source_sha256"] != file_sha256(
            ROOT / "tdmpc2/research/dynamics_shift/reporting/flatness_followups.py")):
        raise ValueError("Control or report implementation changed after preparation")
    return plan


def _save_plan(args, plan):
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    plan["plan_sha256"] = plan_hash(plan)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "plan.json", plan)
    print(args.output / "plan.json")


def prepare_e1(args):
    first, directions, models, banks, bank_index_sha = _sources(args)
    _, old = _prior(args, first, directions, models, banks, bank_index_sha)
    plan = _common_plan(args, "E1_FIXED_PATH", first, models, bank_index_sha, old)
    plan.update(radii=list(RADII), directions=list(PATHS),
                reused_episodes=160, new_episodes=4*2*len(SEEDS)*len(PATHS)*(len(RADII)-2),
                onset_criterion=dict(mean_return_retention=.9, each_seed_floor=.5,
                                     definition="first grid radius failing either criterion"))
    plan["saved_direction_layer_scaled_norms"] = {}
    plan["path_tensor_sha256"] = {}
    for model, selected in models.items():
        geometry = PredictorGeometry.from_model(selected.model)
        plan["saved_direction_layer_scaled_norms"][model] = {}
        plan["path_tensor_sha256"][model] = {}
        for direction in PATHS:
            plan["path_tensor_sha256"][model][direction] = {}
            for radius in RADII[1:]:
                delta = scaled_direction(geometry, selected.model,
                                         directions[model][direction][1], radius)
                plan["path_tensor_sha256"][model][direction][str(radius)] = intervention_hash(geometry, delta)
                if radius == .003:
                    if intervention_hash(geometry, delta) != directions[model][direction][0]["tensor_sha256"]:
                        raise AssertionError("Saved rho=.003 tensor identity changed")
                    plan["saved_direction_layer_scaled_norms"][model][direction] = layer_norms(geometry, delta)
    _save_plan(args, plan)


def _runtime(args):
    import run_dynamics_only_ttt as ttt
    recorded = json.loads((args.nominal / "metadata.json").read_text())["provenance"]["versions"]
    for package in ("ns_gym", "gymnasium", "mujoco", "tensordict", "torchrl",
                    "torch", "numpy", "hydra-core", "omegaconf"):
        if importlib.metadata.version(package) != recorded[package]:
            raise ValueError(f"Pinned runtime version mismatch: {package}")
    if not torch.cuda.is_available():
        raise RuntimeError("Native TD-MPC2 requires a visible CUDA GPU")
    ttt.dependencies()
    return ttt


def _native_agent(args, selected, ttt):
    agent, _ = ttt.load_agent(argparse.Namespace(checkpoint=args.nominal, synthetic=False))
    agent.model._dynamics.load_state_dict(selected.model._dynamics.state_dict(), strict=True)
    agent.model.requires_grad_(False)
    agent.model.eval()
    hashes = model_hashes(agent.model)
    if hashes != selected.descriptor.component_hashes:
        raise ValueError("Native controller differs from canonical checkpoint")
    return agent, PredictorGeometry.from_model(agent.model), hashes, ttt.tree_hash(ttt.aux_state(agent))


def _measure(agent, geometry, hashes, auxiliary_hash, ttt, selected, delta,
             radius, bank, bank_sha, condition, seed):
    geometry.verify(delta, radius)
    identities = tuple((id(p), p.data_ptr()) for p in geometry.parameters(agent.model))
    status, error, result = "PASS", "", {}
    with predictor_perturbation(agent.model, geometry, delta, radius):
        changed = model_hashes(agent.model)
        if any(changed[k] != value for k,value in hashes.items() if k not in ("model", "dynamics")):
            raise AssertionError("Nonpredictor component changed")
        loss = score_bank(agent.model, bank, bank_sha).latent_mse
        try:
            result = _episode(agent, condition, seed, 1. if condition == "nominal" else 2.)
        except (FloatingPointError, ValueError, RuntimeError) as exc:
            if not isinstance(exc, FloatingPointError) and not any(
                    word in str(exc).lower() for word in
                    ("nan", "inf", "nonfinite", "non-finite", "overflow", "invalid value")):
                raise
            status, error = "NUMERICAL_FAILURE", str(exc)
    if (model_hashes(agent.model) != hashes or
            tuple((id(p), p.data_ptr()) for p in geometry.parameters(agent.model)) != identities or
            ttt.tree_hash(ttt.aux_state(agent)) != auxiliary_hash or
            file_sha256(selected.descriptor.path) != selected.descriptor.source_sha256):
        raise AssertionError("Predictor, optimizer, or source not restored")
    return status, error, loss, result


def _old_rows(old_rows, plan, study):
    result = []
    for old in old_rows:
        if study == "E2_MATCHED_MSE" and old["direction"] != "baseline":
            continue
        layer_norms_saved = (plan.get("saved_direction_layer_scaled_norms", {})
                             .get(old["model"], {}).get(old["direction"], []))
        row = {**old, "study":study, "plan_sha256":plan["plan_sha256"],
                       "actual_radius":old["radius"],
                       "layer_scaled_norms":json.dumps(layer_norms_saved),
                       "source_perturbation_sha256":old["perturbation_tensor_sha256"],
                       "terminated":"0", "truncated":"1",
                       "mean_forward_velocity":"", "action_saturation":"",
                       "status":"PASS", "reused":"1", "error":""}
        row["row_sha256"] = _row_hash(row)
        result.append(row)
    return result


def _row_key(row):
    return (row["model"], row["condition"], int(row["evaluation_seed"]),
            row["direction"], float(row["radius"]))


def _open_rows(args, plan, old_rows, study):
    path = args.output / "episodes.csv"
    reused = _old_rows(old_rows, plan, study)
    if not path.exists():
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader(); writer.writerows(reused)
    rows = list(csv.DictReader(path.open()))
    if len(rows) < len(reused) or any(rows[i] != {k:str(v) if v is not None else "" for k,v in old.items()}
                                         for i,old in enumerate(reused)):
        raise ValueError("Reused prefix changed; refusing resume")
    seen = set()
    for row in rows:
        key = _row_key(row)
        if (key in seen or row["row_sha256"] != _row_hash(row) or
                row["plan_sha256"] != plan["plan_sha256"] or
                row["study"] != study or row["status"] not in ("PASS", "NUMERICAL_FAILURE")):
            raise ValueError("Interrupted output contains altered or duplicate rows")
        seen.add(key)
    return path, rows, seen


def _append(path, row):
    row["row_sha256"] = _row_hash(row)
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writerow(row)
        stream.flush()


def _lock(root):
    stream = (root / ".run.lock").open("a+")
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return stream


def _finish(args, plan, rows, expected, report_fn):
    if len(rows) != expected:
        raise AssertionError("Control grid incomplete")
    report = report_fn(args.output, rows)
    completion_status = ("NO_OVERLAP" if plan["study"] == "E2_MATCHED_MSE" and
                         plan["new_episodes"] == 0 else
                         "PASS" if all(r["status"] == "PASS" for r in rows) else "PARTIAL")
    done = dict(status=completion_status,
        study=plan["study"], plan_sha256=plan["plan_sha256"], total_rows=len(rows),
        reused_episodes=sum(r["reused"] == "1" for r in rows),
        new_episodes=sum(r["reused"] != "1" and r["status"] == "PASS" for r in rows),
        numerical_failures=sum(r["status"] == "NUMERICAL_FAILURE" for r in rows),
        csv_sha256=file_sha256(args.output / "episodes.csv"), report=report)
    write_json(args.output / "completion.json", done)
    print(args.output / "completion.json")


def run_e1(args):
    plan = _load_plan(args, "E1_FIXED_PATH")
    first, directions, models, banks, bank_index_sha = _sources(args)
    old_rows, old = _prior(args, first, directions, models, banks, bank_index_sha)
    if (plan["prior_control_csv_sha256"] != old["csv_sha256"] or
            plan["first_order_completion_sha256"] != file_sha256(args.first_order_root / "completion.json") or
            plan["bank_index_sha256"] != bank_index_sha or
            plan["checkpoint_sha256"] != {k:v.descriptor.source_sha256 for k,v in models.items()}):
        raise ValueError("E1 plan input provenance changed")
    ttt = _runtime(args)
    from research.dynamics_shift.reporting.flatness_followups import e1_report
    with _lock(args.output):
        path, rows, seen = _open_rows(args, plan, old_rows, "E1_FIXED_PATH")
        if (args.output / "completion.json").exists():
            raise FileExistsError("Completed E1 output is immutable")
        for row in rows[len(old_rows):]:
            key = _row_key(row)
            model, condition, seed, direction, radius = key
            if (direction not in PATHS or radius not in RADII[1:-1] or
                    row["checkpoint_sha256"] != models[model].descriptor.source_sha256 or
                    row["prediction_bank_sha256"] != banks[(condition, seed)][1] or
                    row["source_perturbation_sha256"] != directions[model][direction][0]["tensor_sha256"] or
                    row["perturbation_tensor_sha256"] != plan["path_tensor_sha256"][model][direction][str(radius)]):
                raise ValueError("Resumed E1 row provenance differs")
        for model, selected in models.items():
            agent, geometry, hashes, auxiliary = _native_agent(args, selected, ttt)
            cpu_geometry = PredictorGeometry.from_model(selected.model)
            for condition in ("nominal", "shifted"):
                for seed in SEEDS:
                    bank, bank_sha = banks[(condition, seed)]
                    prior = next(r for r in old_rows if (r["model"],r["condition"],
                        int(r["evaluation_seed"]),r["direction"]) == (model,condition,seed,"baseline"))
                    base = float(prior["fixed_bank_base_loss"])
                    for direction in PATHS:
                        source, tensors = directions[model][direction]
                        for radius in RADII[1:-1]:
                            key = model, condition, seed, direction, radius
                            if key in seen:
                                continue
                            cpu_delta = scaled_direction(cpu_geometry, selected.model, tensors, radius)
                            delta = tuple(x.to(device=p.device, dtype=p.dtype) for x,p in
                                zip(cpu_delta, geometry.parameters(agent.model)))
                            tensor_sha = intervention_hash(geometry, delta)
                            if tensor_sha != plan["path_tensor_sha256"][model][direction][str(radius)]:
                                raise ValueError("Fixed-path tensor differs from prepared plan")
                            status, error, loss, result = _measure(agent, geometry, hashes, auxiliary,
                                ttt, selected, delta, radius, bank, bank_sha, condition, seed)
                            if status == "PASS" and result["initial_observation_sha256"] != prior["initial_observation_sha256"]:
                                raise AssertionError("Matched initial observation changed")
                            ret = result.get("episode_return", "")
                            row = dict(study="E1_FIXED_PATH", plan_sha256=plan["plan_sha256"],
                                model=model, checkpoint_sha256=selected.descriptor.source_sha256,
                                condition=condition, evaluation_seed=seed, direction=direction,
                                radius=radius, actual_radius=geometry.distance(delta),
                                layer_scaled_norms=json.dumps(layer_norms(geometry, delta)),
                                source_perturbation_sha256=source["tensor_sha256"],
                                perturbation_tensor_sha256=tensor_sha,
                                prediction_bank_sha256=bank_sha, fixed_bank_base_loss=base,
                                fixed_bank_perturbed_loss=loss, fixed_bank_loss_change=loss-base,
                                episode_return=ret, baseline_return=prior["episode_return"],
                                paired_delta_return=ret-float(prior["episode_return"]) if status == "PASS" else "",
                                episode_length=result.get("episode_length", ""),
                                initial_observation_sha256=result.get("initial_observation_sha256", ""),
                                nominal_damping=result.get("nominal_damping", ""),
                                applied_damping=result.get("applied_damping", ""),
                                terminated=result.get("terminated", ""),
                                truncated=result.get("truncated", ""),
                                mean_forward_velocity=result.get("mean_forward_velocity", ""),
                                action_saturation=result.get("action_saturation", ""),
                                status=status, reused="0", error=error)
                            _append(path, row); rows.append({k:str(v) for k,v in row.items()}); seen.add(key)
        _finish(args, plan, rows, 760, e1_report)


def _calibration_banks(args, model, condition):
    directory = args.flatness_root / f"{model}_cal_{condition}"
    manifest = json.loads((directory / "manifest.json").read_text())
    calibration = manifest["calibration_bank"]
    cal_path = _local_source(calibration["path"])
    if file_sha256(cal_path) != calibration["sha256"]:
        raise ValueError("Calibration bank hash changed")
    index = json.loads((args.bank_root / "dataset_index.json").read_text())
    by_name = {entry["file"]:entry for entry in index}
    if len(by_name) != len(index):
        raise ValueError("Duplicate validation-bank index entries")
    number, severity = (2, 1.) if condition == "nominal" else (5, 2.)
    heldout = []
    for seed in range(43000012, 43000017):
        filename = f"condition-{number:02d}-seed-{seed}.npz"
        entry = by_name[filename]
        if (entry["seed"] != seed or entry["source"] != "closed_loop_frozen" or
                entry["condition"] != dict(family="damping", parameter="bthigh_damping",
                                           severity=severity, schedule="fixed")):
            raise ValueError("Independent validation-bank protocol differs")
        path = args.bank_root / filename
        if file_sha256(path) != entry["sha256"]:
            raise ValueError("Independent validation-bank hash changed")
        heldout.append((path, entry["sha256"]))
    if (len(heldout) != 5 or len({sha for _,sha in heldout}) != 5 or
            calibration["sha256"] in {sha for _,sha in heldout}):
        raise ValueError("Calibration/validation split differs")
    return (cal_path, calibration["sha256"]), heldout


def prepare_e2(args):
    e1_done = json.loads((args.e1_root / "completion.json").read_text())
    if (e1_done["status"] != "PASS" or e1_done["study"] != "E1_FIXED_PATH" or
            e1_done["total_rows"] != 760 or
            file_sha256(args.e1_root / "episodes.csv") != e1_done["csv_sha256"]):
        raise ValueError("Complete E1 control data required for E2 eligibility")
    e1_rows = list(csv.DictReader((args.e1_root / "episodes.csv").open()))
    first, directions, models, banks, bank_index_sha = _sources(args)
    _, old = _prior(args, first, directions, models, banks, bank_index_sha)
    plan = _common_plan(args, "E2_MATCHED_MSE", first, models, bank_index_sha, old)
    plan.update(e1_completion_sha256=file_sha256(args.e1_root / "completion.json"),
                e1_csv_sha256=e1_done["csv_sha256"],
                match_directions=list(MATCH_DIRECTIONS), maximum_radius=.003,
                minimum_epsilon=1e-6,
                calibration_tolerance="max(1e-8, 0.05*epsilon)",
                validation_tolerance="pair: max(2e-7, 0.10*min(heldout means)); each heldout mean >= 1e-6",
                validation_seeds=list(range(43000012, 43000017)),
                eligibility=dict(mean_retention=.9, each_seed_floor=.5), matches=[])
    matches = []
    for model, selected in models.items():
        geometry = PredictorGeometry.from_model(selected.model)
        before = model_hashes(selected.model)
        for condition in ("nominal", "shifted"):
            ceiling = noncollapsed_ceiling(e1_rows, model, condition)
            record = dict(model=model, condition=condition, max_noncollapsed_radius=ceiling)
            if ceiling == 0:
                record.update(status="NO_OVERLAP", reason="No noncollapsed positive E1 radius")
                matches.append(record); continue
            calibration, heldout = _calibration_banks(args, model, condition)
            curves = {}
            for direction in MATCH_DIRECTIONS:
                _, tensors = directions[model][direction]
                curves[direction] = [(radius, fixed_bank_delta(selected.model, geometry,
                    *calibration, scaled_direction(geometry, selected.model, tensors, radius), radius)[2])
                    for radius in RADII if radius <= ceiling]
            match = match_calibration(curves, max_radius=ceiling)
            record.update(calibration_bank_sha256=calibration[1],
                          validation_bank_sha256=[sha for _,sha in heldout],
                          calibration_curves=curves)
            if match["status"] != "ELIGIBLE":
                record.update(match); matches.append(record); continue
            epsilon = match["epsilon"]
            record.update(epsilon=epsilon, directions={})
            accepted = True
            validation_by_direction = {}
            for direction in MATCH_DIRECTIONS:
                source, tensors = directions[model][direction]
                def measure(radius):
                    delta = scaled_direction(geometry, selected.model, tensors, radius)
                    return fixed_bank_delta(selected.model, geometry, *calibration, delta, radius)[2]
                result = bisect_match(measure, match["intervals"][direction], epsilon,
                    tolerance=max(1e-8, .05*epsilon))
                if result["status"] != "MATCHED":
                    accepted = False
                radius = result.get("radius", 0.)
                delta = scaled_direction(geometry, selected.model, tensors, radius)
                validation = [fixed_bank_delta(selected.model, geometry, *bank, delta, radius)[2]
                              for bank in heldout]
                validation_by_direction[direction] = validation
                average = sum(validation) / len(validation)
                record["directions"][direction] = dict(**result,
                    validation_delta_mse=validation, validation_mean=average,
                    validation_error=abs(average-epsilon),
                    source_perturbation_sha256=source["tensor_sha256"],
                    actual_radius=geometry.distance(delta),
                    layer_scaled_norms=layer_norms(geometry, delta),
                    tensor_sha256=intervention_hash(geometry, delta))
            heldout_check = validate_heldout_match(epsilon, validation_by_direction)
            for direction in MATCH_DIRECTIONS:
                record["directions"][direction]["validation_tolerance"] = heldout_check["pair_tolerance"]
            record["validation_pair_error"] = heldout_check["pair_error"]
            record["validation_pair_tolerance"] = heldout_check["pair_tolerance"]
            record["status"] = ("MATCHED" if accepted and
                                heldout_check["status"] == "MATCHED" else
                                "OUT_OF_TOLERANCE")
            if record["status"] == "OUT_OF_TOLERANCE":
                record["reason"] = ("Calibration or independent held-out Delta MSE "
                                    "failed the prespecified tolerance")
            if accepted:
                record["tensor_files"] = {}
                for direction in MATCH_DIRECTIONS:
                    _, tensors = directions[model][direction]
                    radius = record["directions"][direction]["radius"]
                    delta = scaled_direction(geometry, selected.model, tensors, radius)
                    filename = f"{model}_{condition}_{direction}.pt"
                    record["tensor_files"][direction] = filename
                    # Saved only after output directory is created below.
                    record["directions"][direction]["_tensors"] = {
                        name: tensor.detach().cpu().clone() for name,tensor in zip(geometry.names,delta)}
            matches.append(record)
        if model_hashes(selected.model) != before:
            raise AssertionError("E2 calibration changed model")
    plan["matches"] = [{k:v for k,v in record.items() if k != "directions"} |
        ({"directions":{d:{k:v for k,v in info.items() if k != "_tensors"}
                        for d,info in record["directions"].items()}} if "directions" in record else {})
        for record in matches]
    plan["new_episodes"] = 2*len(SEEDS)*sum(r["status"] == "MATCHED" for r in matches)
    _save_plan(args, plan)
    for record in matches:
        if record["status"] != "MATCHED":
            continue
        for direction, filename in record["tensor_files"].items():
            with (args.output / filename).open("xb") as stream:
                torch.save(record["directions"][direction]["_tensors"], stream)
            loaded = torch.load(args.output / filename, map_location="cpu", weights_only=True)
            if state_hash(loaded) != record["directions"][direction]["tensor_sha256"]:
                raise AssertionError("Matched tensor serialization changed")
    write_json(args.output / "tensor_hashes.json",
        {record["model"]+"/"+record["condition"]+"/"+direction:file_sha256(args.output / filename)
         for record in matches if record["status"] == "MATCHED"
         for direction,filename in record["tensor_files"].items()})
    print(dict(eligible=sum(r["status"] == "MATCHED" for r in matches),
               new_episodes=plan["new_episodes"]))


def run_e2(args):
    plan = _load_plan(args, "E2_MATCHED_MSE")
    if (file_sha256(args.e1_root / "completion.json") != plan["e1_completion_sha256"] or
            file_sha256(args.e1_root / "episodes.csv") != plan["e1_csv_sha256"]):
        raise ValueError("E1 source changed")
    first, directions, models, banks, bank_index_sha = _sources(args)
    old_rows, old = _prior(args, first, directions, models, banks, bank_index_sha)
    if (plan["prior_control_csv_sha256"] != old["csv_sha256"] or
            plan["first_order_completion_sha256"] != file_sha256(args.first_order_root / "completion.json") or
            plan["bank_index_sha256"] != bank_index_sha or
            plan["checkpoint_sha256"] != {k:v.descriptor.source_sha256 for k,v in models.items()}):
        raise ValueError("E2 plan input changed")
    from research.dynamics_shift.reporting.flatness_followups import e2_report
    with _lock(args.output):
        path, rows, seen = _open_rows(args, plan, old_rows, "E2_MATCHED_MSE")
        if (args.output / "completion.json").exists():
            raise FileExistsError("Completed E2 output is immutable")
        matches = [x for x in plan["matches"] if x["status"] == "MATCHED"]
        expected = {(item["model"], item["condition"], direction):item["directions"][direction]
                    for item in matches for direction in MATCH_DIRECTIONS}
        for row in rows[40:]:
            model, condition, seed, direction, radius = _row_key(row)
            spec = expected.get((model, condition, direction))
            if (spec is None or radius != spec["radius"] or
                    row["checkpoint_sha256"] != models[model].descriptor.source_sha256 or
                    row["prediction_bank_sha256"] != banks[(condition, seed)][1] or
                    row["perturbation_tensor_sha256"] != spec["tensor_sha256"]):
                raise ValueError("Resumed E2 row provenance differs")
        if matches:
            ttt = _runtime(args)
            tensor_hashes = json.loads((args.output / "tensor_hashes.json").read_text())
            for model, selected in models.items():
                relevant = [x for x in matches if x["model"] == model]
                if not relevant:
                    continue
                agent, geometry, hashes, auxiliary = _native_agent(args, selected, ttt)
                for item in relevant:
                    condition = item["condition"]
                    for seed in SEEDS:
                        bank, bank_sha = banks[(condition, seed)]
                        prior = next(r for r in old_rows if (r["model"],r["condition"],
                            int(r["evaluation_seed"]),r["direction"]) ==
                            (model,condition,seed,"baseline"))
                        for direction in MATCH_DIRECTIONS:
                            spec = item["directions"][direction]
                            radius = spec["radius"]
                            key = model, condition, seed, direction, radius
                            if key in seen:
                                continue
                            filename = item["tensor_files"][direction]
                            if file_sha256(args.output / filename) != tensor_hashes[model+"/"+condition+"/"+direction]:
                                raise ValueError("Matched perturbation file changed")
                            tensors = torch.load(args.output / filename, map_location="cpu", weights_only=True)
                            if state_hash(tensors) != spec["tensor_sha256"] or set(tensors) != set(geometry.names):
                                raise ValueError("Matched perturbation content changed")
                            delta = tuple(tensors[name].to(device=p.device, dtype=p.dtype)
                                for name,p in zip(geometry.names,geometry.parameters(agent.model)))
                            geometry.verify(delta, radius, boundary=True)
                            status, error, loss, result = _measure(agent, geometry, hashes, auxiliary,
                                ttt, selected, delta, radius, bank, bank_sha, condition, seed)
                            if status == "PASS" and result["initial_observation_sha256"] != prior["initial_observation_sha256"]:
                                raise AssertionError("Matched initial observation changed")
                            ret = result.get("episode_return", "")
                            row = dict(study="E2_MATCHED_MSE", plan_sha256=plan["plan_sha256"],
                                model=model, checkpoint_sha256=selected.descriptor.source_sha256,
                                condition=condition, evaluation_seed=seed, direction=direction,
                                radius=radius, actual_radius=geometry.distance(delta),
                                layer_scaled_norms=json.dumps(layer_norms(geometry, delta)),
                                source_perturbation_sha256=spec["source_perturbation_sha256"],
                                perturbation_tensor_sha256=spec["tensor_sha256"],
                                prediction_bank_sha256=bank_sha,
                                fixed_bank_base_loss=prior["fixed_bank_base_loss"],
                                fixed_bank_perturbed_loss=loss,
                                fixed_bank_loss_change=loss-float(prior["fixed_bank_base_loss"]),
                                episode_return=ret, baseline_return=prior["episode_return"],
                                paired_delta_return=ret-float(prior["episode_return"]) if status == "PASS" else "",
                                episode_length=result.get("episode_length", ""),
                                initial_observation_sha256=result.get("initial_observation_sha256", ""),
                                nominal_damping=result.get("nominal_damping", ""),
                                applied_damping=result.get("applied_damping", ""),
                                terminated=result.get("terminated", ""),
                                truncated=result.get("truncated", ""),
                                mean_forward_velocity=result.get("mean_forward_velocity", ""),
                                action_saturation=result.get("action_saturation", ""),
                                status=status, reused="0", error=error)
                            _append(path,row); rows.append({k:str(v) for k,v in row.items()}); seen.add(key)
        _finish(args, plan, rows, 40+plan["new_episodes"], e2_report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("e1-prepare","e1-run","e2-prepare","e2-run"))
    p.add_argument("--first-order-root", type=Path, required=True)
    p.add_argument("--flatness-root", type=Path, required=True)
    p.add_argument("--prior-control", type=Path, required=True)
    p.add_argument("--nominal", type=Path, required=True)
    p.add_argument("--bank-root", type=Path, required=True)
    p.add_argument("--e1-root", type=Path, help="Completed E1 output for E2")
    p.add_argument("--output", type=Path, required=True)
    args=p.parse_args()
    if args.command.startswith("e2") and args.e1_root is None:
        p.error("E2 requires --e1-root")
    {"e1-prepare":prepare_e1,"e1-run":run_e1,
     "e2-prepare":prepare_e2,"e2-run":run_e2}[args.command](args)


if __name__ == "__main__":
    main()

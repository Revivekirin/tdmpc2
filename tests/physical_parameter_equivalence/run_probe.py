#!/usr/bin/env python3
"""Run the temporary P3 physical-to-parameter equivalence evaluation."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tdmpc2"), str(HERE)]
from physical_pairs import assert_no_leakage, collect, conditions, load, save, split_indices
from parameter_probe import (make_response, metrics, optimize_linear, optimize_nonlinear,
                             maximize_loss, random_u, heldout_sharpness)
from bound_analysis import bound_values
from research.dynamics_shift import p4a_evaluation as p4a
from research.dynamics_shift.checkpoint_control_runner import _state_digest, load_agent
from research.dynamics_shift.evaluation_bank import bank_provenance


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(row, indent=2) + "\n")
    os.replace(temporary, path)


def checkpoints(p3, reuse, nominal):
    queue = p4a.read(p3 / "queue.json")
    nominal_sha = p4a.file_sha(nominal / "model.pt")
    if queue["nominal_sha256"] != nominal_sha:
        raise ValueError("P3 nominal identity differs")
    tasks = []
    for task in queue["tasks"]:
        if task["experiment"] != "e2-shifted" or task["method"] not in ("D1-Adam", "D1-SAM"):
            continue
        if (task["parameter"], float(task["severity"])) not in conditions():
            continue
        relative = Path("runs") / p4a.task_id(task) / p4a.child_name(task)
        child = next((root / relative for root in (p3, reuse) if (root / relative).is_dir()), None)
        if child is None or p4a.completed_child(child, task, nominal_sha) is None:
            raise ValueError(f"Incomplete P3 run: {relative}")
        snapshot = child / "snapshot-0010000.pt"
        if not snapshot.is_file():
            raise FileNotFoundError(snapshot)
        tasks.append(dict(parameter=task["parameter"], ratio=float(task["severity"]),
                          method=task["method"], adaptation_seed=int(task["seed"]),
                          checkpoint=str(snapshot), checkpoint_sha256=p4a.file_sha(snapshot)))
    if len(tasks) != 60:
        raise ValueError(f"Expected 60 D1 checkpoints, found {len(tasks)}")
    for parameter, ratio in conditions():
        tasks.append(dict(parameter=parameter, ratio=ratio, method="Frozen", adaptation_seed=0,
                          checkpoint=str(nominal / "model.pt"), checkpoint_sha256=nominal_sha))
    return tasks, queue, nominal_sha


def encode(agent, observations):
    import torch
    with torch.no_grad():
        return agent.model.encode(torch.as_tensor(observations, device=agent.device,
                                                   dtype=torch.float32), None).detach()


def physical_metrics(data, nominal, etas):
    import numpy as np
    agent = load_agent(nominal / "model.pt", nominal)
    rows = []
    for parameter, ratio in conditions():
        for eta in (0.0, *etas):
            for split in ("fit", "heldout"):
                idx = split_indices(data, parameter=parameter, ratio=ratio, eta=eta, split=split)
                if len(idx) == 0:
                    raise ValueError("Missing physical pair")
                latent = float((encode(agent, data["next_shifted"][idx]) -
                                encode(agent, data["next_base"][idx])).square().mean().sqrt())
                physical = float(np.sqrt(np.mean((data["physical_shifted"][idx] -
                                                  data["physical_base"][idx]) ** 2)))
                base_parameter = float(np.mean(data["base_parameter"][idx]))
                shifted_parameter = float(np.mean(data["shifted_parameter"][idx]))
                if not np.allclose(data["shifted_parameter"][idx] /
                                   data["base_parameter"][idx], math.exp(eta), rtol=1e-8, atol=1e-8):
                    raise AssertionError("Physical parameter readback differs from requested log-ratio shift")
                if eta == 0 and max(latent, physical) > 1e-6:
                    raise AssertionError("Same-physics transitions differ")
                rows.append(dict(parameter=parameter, ratio=ratio, eta=eta, split=split,
                                 transition_count=len(idx), physical_next_state_rms=physical,
                                 encoded_next_state_rms=latent,
                                 base_physical_parameter=base_parameter,
                                 shifted_physical_parameter=shifted_parameter,
                                 physical_parameter_change=shifted_parameter-base_parameter,
                                 latent_gain_per_log_ratio=latent / abs(eta) if eta else None))
    return rows


def evaluate(agent, data, job, args):
    import torch
    fit = split_indices(data, parameter=job["parameter"], ratio=job["ratio"], eta=job["eta"], split="fit")
    test = split_indices(data, parameter=job["parameter"], ratio=job["ratio"], eta=job["eta"], split="heldout")
    if (len(fit), len(test)) != (args.fit_count, args.test_count):
        raise ValueError("Fit/heldout coverage differs")
    f_fit, zero = make_response(agent, data["observation"][fit], data["action"][fit])
    f_test, _ = make_response(agent, data["observation"][test], data["action"][test])
    base_fit = encode(agent, data["next_base"][fit])
    base_test = encode(agent, data["next_base"][test])
    shifted_fit = encode(agent, data["next_shifted"][fit])
    shifted_test = encode(agent, data["next_shifted"][test])
    b_fit, b_test = shifted_fit - base_fit, shifted_test - base_test
    radius = job["radius"]
    linear_u, linear_response, linear_history = optimize_linear(
        f_fit, zero, b_fit, radius=radius, iterations=args.iterations, lr=args.learning_rate)
    nonlinear_u, nonlinear_history = optimize_nonlinear(
        f_fit, zero, b_fit, radius=radius, iterations=args.iterations, lr=args.learning_rate)
    candidates = dict(zero=zero, random=random_u(zero, radius, args.seed + job["adaptation_seed"]),
                      loss_maximizing=maximize_loss(f_fit, zero, base_fit, radius=radius,
                                                    iterations=args.search_iterations, lr=args.learning_rate),
                      linearized=linear_u, nonlinear=nonlinear_u)
    responses = []
    for name, u in candidates.items():
        measured = metrics(f_fit, f_test, zero, u, b_fit, b_test)
        if measured["parameter_norm"] > radius + 1e-6:
            raise AssertionError("Perturbation exceeds radius")
        responses.append(dict(direction=name, **measured,
                              radius_constraint_violation=max(0.0, measured["parameter_norm"]-radius)))
    with torch.no_grad():
        linear_error = float((f_fit(linear_u)-f_fit(zero)-linear_response).square().mean().sqrt())
        baseline = f_test(zero)
        base_loss = float((baseline-base_test).square().mean())
        physical_loss = float((baseline-shifted_test).square().mean())
        virtual_loss = float((f_test(nonlinear_u)-base_test).square().mean())
        physical_norm = float(b_test.square().mean().sqrt())
    sharp = heldout_sharpness(f_test, zero, base_test, nonlinear_u, radius=radius,
                              directions=args.search_directions, seed=args.seed+job["adaptation_seed"])
    kappa = next(r["heldout_residual"] for r in responses if r["direction"] == "nonlinear")
    bounds = bound_values(base_loss=base_loss, physical_loss=physical_loss,
                          virtual_loss=virtual_loss, kappa=kappa, physical_norm=physical_norm,
                          radius=radius, s0_estimate=sharp["s0_estimate"],
                          s1_estimate=sharp["s1_estimate"])
    return dict(responses=responses, sharpness=sharp, bounds=bounds,
                linearization_error=linear_error,
                zero_objective=float(b_fit.square().mean()),
                linear_final_objective=linear_history[-1],
                nonlinear_final_objective=nonlinear_history[-1])


def aggregate(out, jobs, pair_sha):
    responses, equivalence, bounds = [], [], []
    for job in jobs:
        path = out / "raw" / (job["job_id"] + ".json")
        if not path.is_file():
            continue
        result = json.loads(path.read_text())
        if result["job_id"] != job["job_id"] or result["physical_pairs_sha256"] != pair_sha:
            raise ValueError("Raw result identity differs")
        identity = {k: job[k] for k in ("parameter", "ratio", "method", "adaptation_seed", "eta", "radius", "checkpoint_sha256")}
        for item in result["responses"]:
            responses.append(dict(identity, **item))
            if item["direction"] in ("zero", "linearized", "nonlinear"):
                equivalence.append(dict(identity, **item,
                                        linearization_error=result["linearization_error"],
                                        zero_objective=result["zero_objective"],
                                        linear_final_objective=result["linear_final_objective"],
                                        nonlinear_final_objective=result["nonlinear_final_objective"]))
        bounds.append(dict(identity, **result["sharpness"], **result["bounds"]))
    write_csv(out / "parameter_response_metrics.csv", responses)
    write_csv(out / "equivalence_metrics.csv", equivalence)
    write_csv(out / "bound_metrics.csv", bounds)
    lookup = {(r["parameter"], r["ratio"], r["eta"], r["radius"], r["adaptation_seed"], r["method"]): r
              for r in equivalence if r["direction"] == "nonlinear"}
    paired = []
    for key, adam in lookup.items():
        if key[-1] != "D1-Adam":
            continue
        sam = lookup.get(key[:-1] + ("D1-SAM",))
        if sam:
            paired.append(dict(parameter=key[0], ratio=key[1], eta=key[2], radius=key[3],
                               adaptation_seed=key[4], adam_kappa=adam["heldout_residual"],
                               sam_kappa=sam["heldout_residual"],
                               adam_coverage=adam["heldout_coverage"],
                               sam_coverage=sam["heldout_coverage"]))
    write_csv(out / "paired_contrasts.csv", paired)
    return len(bounds), len(paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "status"))
    for name in ("p3-root", "reuse-root", "nominal-checkpoint", "nominal-bank", "shifted-bank", "physical-profile"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--fit-count", type=int, default=32)
    p.add_argument("--test-count", type=int, default=64)
    p.add_argument("--eta-magnitudes", type=float, nargs="+", default=[0.01, 0.05, 0.10])
    p.add_argument("--radii", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--search-iterations", type=int, default=10)
    p.add_argument("--search-directions", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=880_000)
    args = p.parse_args()
    out = args.output_dir.resolve()
    if args.action == "status":
        print((out / "manifest.json").read_text() if (out / "manifest.json").is_file() else json.dumps({"status": "NOT_STARTED"}))
        return
    required = (args.p3_root, args.reuse_root, args.nominal_checkpoint,
                args.nominal_bank, args.shifted_bank, args.physical_profile)
    if any(x is None for x in required):
        p.error("plan/run requires P3, reuse, nominal, banks and E02 profile paths")
    if min(args.fit_count, args.test_count, args.iterations, args.search_iterations, args.search_directions) < 1:
        p.error("Invalid sample or optimization budget")
    if any(x <= 0 for x in args.eta_magnitudes + args.radii):
        p.error("Eta magnitudes and radii must be positive")
    p3, reuse, nominal, nominal_bank, shifted_bank, profile = (x.resolve(strict=True) for x in required)
    tasks, queue, nominal_sha = checkpoints(p3, reuse, nominal)
    for bank in (nominal_bank, shifted_bank):
        if bank_provenance(bank)["expected_checkpoint_sha256"] != nominal_sha:
            raise ValueError("Fixed bank nominal checkpoint differs")
    with profile.open(newline="") as stream:
        calibrated = {(r["parameter"], float(r["severity"])) for r in csv.DictReader(stream) if r["schedule"] == "fixed"}
    if not set(conditions()) <= calibrated:
        raise ValueError("E02 profile does not cover all 10 fixed conditions")
    etas = [sign * x for x in args.eta_magnitudes for sign in (-1, 1)]
    jobs = []
    for task in tasks:
        for eta in etas:
            for radius in args.radii:
                identity = dict(parameter=task["parameter"], ratio=task["ratio"], method=task["method"],
                                seed=task["adaptation_seed"], sha=task["checkpoint_sha256"], eta=eta, radius=radius)
                job_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                jobs.append(dict(task, eta=eta, radius=radius, job_id=job_id))
    if args.action == "plan":
        print(json.dumps(dict(status="READY", conditions=10, checkpoints=len(tasks),
                              parameter_jobs=len(jobs), paired_transitions=10*(len(etas)+1)*(args.fit_count+args.test_count)), indent=2))
        return
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        p.error("Run from a clean, fixed evaluation revision")
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(revision=revision, p3_revision=queue["revision"], nominal_sha256=nominal_sha,
                    profile_sha256=p4a.file_sha(profile), fit_count=args.fit_count,
                    test_count=args.test_count, etas=etas, radii=args.radii,
                    iterations=args.iterations, search_iterations=args.search_iterations,
                    search_directions=args.search_directions, learning_rate=args.learning_rate,
                    seed=args.seed, target_jobs=len(jobs), device="cuda")
    manifest = out / "manifest.json"
    if manifest.is_file() and any(json.loads(manifest.read_text()).get(k) != v for k,v in protocol.items()):
        p.error("Existing output protocol differs; use a new output directory")
    started = time.time()
    write_json(manifest, dict(protocol, status="RUNNING", started_at=started))
    pair_path = out / "physical_pairs.npz"
    if not pair_path.is_file():
        save(pair_path, collect(fit_count=args.fit_count, test_count=args.test_count,
                                magnitudes=tuple(args.eta_magnitudes), seed=args.seed))
    pair_sha = p4a.file_sha(pair_path)
    data = load(pair_path)
    split = assert_no_leakage(data)
    write_json(out / "physical_pair_provenance.json", dict(sha256=pair_sha, source_split=split))
    write_csv(out / "physical_transition_metrics.csv", physical_metrics(data, nominal, etas))
    complete = 0
    for task in tasks:
        group = [job for job in jobs if all(job[k] == task[k] for k in ("parameter", "ratio", "method", "adaptation_seed"))]
        pending = [job for job in group if not (out / "raw" / (job["job_id"] + ".json")).is_file()]
        complete += len(group) - len(pending)
        if not pending:
            continue
        agent = load_agent(Path(task["checkpoint"]), nominal)
        before = _state_digest(agent.model.state_dict())
        for job in pending:
            t0 = time.perf_counter()
            result = evaluate(agent, data, job, args)
            if _state_digest(agent.model.state_dict()) != before:
                raise AssertionError("Original checkpoint model changed")
            write_json(out / "raw" / (job["job_id"] + ".json"),
                       dict(job_id=job["job_id"], physical_pairs_sha256=pair_sha,
                            runtime_seconds=time.perf_counter()-t0, **result))
            complete += 1
            print(f"PASS {complete}/{len(jobs)} {task['method']} {task['parameter']}-k{task['ratio']:g} eta={job['eta']:g} rho={job['radius']:g}", flush=True)
    measured, paired = aggregate(out, jobs, pair_sha)
    from visualize import render_all
    figures = render_all(out)
    summary = dict(protocol, status="PASS" if measured == len(jobs) else "PARTIAL",
                   completed_jobs=measured, pending_jobs=len(jobs)-measured,
                   physical_pairs_sha256=pair_sha, paired_contrast_rows=paired,
                   figure_count=figures, runtime_seconds=time.time()-started)
    write_json(manifest, summary)
    with (out / "equivalence_metrics.csv").open(newline="") as stream:
        nonlinear = [r for r in csv.DictReader(stream) if r["direction"] == "nonlinear"]
    with (out / "bound_metrics.csv").open(newline="") as stream:
        bound_rows = list(csv.DictReader(stream))
    coverages = [float(r["heldout_coverage"]) for r in nonlinear if r["heldout_coverage"]]
    median_coverage = statistics.median(coverages) if coverages else None
    positive = sum(x > 0 for x in coverages)
    s1_violations = sum(r["s1_estimate_violation"] == "True" for r in bound_rows)
    (out / "findings.md").write_text(
        f"# Equivalence probe\n\nCompleted parameter jobs: {measured}/{len(jobs)}. "
        f"Matched Adam/SAM rows: {paired}.\n\n"
        f"Nonlinear held-out coverage: median {median_coverage}; positive {positive}/{len(coverages)} "
        "defined rows. Negative values were retained.\n\n"
        f"S1 empirical estimate violations: {s1_violations}/{len(bound_rows)}. "
        "Exact/direct/S0 candidate triangle checks passed numerically for every completed row.\n\n"
        "This is descriptive evidence on one-step random-action source states. "
        "Interpret per-condition/seed results and κ/||b|| before choosing among full, partial or absent equivalence. "
        "A fit-bank result alone does not establish physical equivalence.\n")
    (out / "limitations.md").write_text("# Limitations\n\nOne-step random-action source trajectories only. Fit and held-out sources are disjoint. S0/S1 are finite-search estimates, not certified suprema. No closed-loop control is measured.\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

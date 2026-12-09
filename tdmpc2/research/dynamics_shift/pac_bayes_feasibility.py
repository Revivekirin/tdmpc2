"""Read-only Gaussian-prior PAC-Bayes feasibility calculations for P3 dynamics."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

from . import p4a_evaluation as p4a


METHODS = ("D1-Adam", "D1-SAM", "DH-Adam", "DH-SAM",
           "DQ1-Adam", "DQ1-SAM", "DQH-Adam", "DQH-SAM")
RADII = (1e-4, 1e-3, 1e-2)
N_VALUES = (100, 1000, 10000)
DELTA = 0.05


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Empty result: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dynamics_state(payload, reference):
    """Resolve existing full or adapter-only snapshots; only dynamics tensors count."""
    import torch

    if isinstance(payload.get("model"), dict):
        source = payload["model"]
        state = {key.removeprefix("_dynamics."): value for key, value in source.items()
                 if key.startswith("_dynamics.")}
    else:
        adapter = payload.get("adapter")
        state = adapter.get("predictor") if isinstance(adapter, dict) else None
    if not isinstance(state, dict) or set(state) != set(reference):
        raise ValueError("Snapshot dynamics keys differ from nominal parent")
    for key, value in state.items():
        prior = reference[key]
        if not isinstance(value, torch.Tensor) or value.shape != prior.shape or value.dtype != prior.dtype:
            raise ValueError(f"Incompatible dynamics tensor: {key}")
    return state


def displacement(reference, adapted):
    """Accumulate exact saved-tensor displacement in float64 on CPU."""
    total = 0.0
    for key in sorted(reference):
        delta = adapted[key].detach().cpu().double() - reference[key].detach().cpu().double()
        total += float(delta.square().sum())
    return math.sqrt(total)


def complexity(kl, n, delta=DELTA):
    if kl < 0 or n <= 0 or not 0 < delta < 1:
        raise ValueError("Invalid complexity arguments")
    return math.sqrt((kl + math.log(2 * math.sqrt(n) / delta)) / (2 * n))


def feasibility(displacement_norm, p, rho, sigma, n, *, delta=DELTA, chi2_sf=None):
    """Posterior N(theta,sigma²I); prior N(theta0,sigma²I)."""
    if not all(math.isfinite(v) and v > 0 for v in (rho, sigma, n, p)):
        raise ValueError("rho, sigma, n and p must be positive finite")
    if not math.isfinite(displacement_norm) or displacement_norm < 0:
        raise ValueError("Invalid displacement")
    if chi2_sf is None:
        from scipy.stats import chi2
        chi2_sf = chi2.sf
    kl = displacement_norm ** 2 / (2 * sigma ** 2)
    tail = float(chi2_sf((rho / sigma) ** 2, p))
    if not 0 <= tail <= 1:
        raise ValueError("Invalid chi-square survival probability")
    comp = complexity(kl, n, delta)
    return dict(kl=kl, tail_probability=tail, normalized_complexity=comp,
                feasibility_penalty=comp + tail)


def snapshot_tasks(p3_root, reuse_root, nominal_checkpoint):
    """Select all completed E2 final snapshots without changing P3 outputs."""
    p3_root, reuse_root, nominal_checkpoint = map(Path, (p3_root, reuse_root, nominal_checkpoint))
    queue = p4a.read(p3_root / "queue.json")
    completion = p4a.read(p3_root / "queue_completion.json")
    if completion.get("status") != "PASS":
        raise ValueError("P3 queue is not complete")
    nominal_sha = file_sha(nominal_checkpoint / "model.pt")
    if queue["nominal_sha256"] != nominal_sha:
        raise ValueError("Nominal parent SHA differs from P3 queue")
    selected = []
    for task in queue["tasks"]:
        if task["experiment"] != "e2-shifted":
            continue
        if task["method"] not in METHODS:
            raise ValueError(f"Unexpected E2 method: {task['method']}")
        relative = Path("runs") / p4a.task_id(task) / p4a.child_name(task)
        child = next((root / relative for root in (p3_root, reuse_root)
                      if (root / relative).is_dir()), None)
        if child is None or p4a.completed_child(child, task, nominal_sha) is None:
            raise ValueError(f"Incomplete E2 run: {relative}")
        snapshot = child / "snapshot-0010000.pt"
        if not snapshot.is_file():
            raise FileNotFoundError(snapshot)
        selected.append(dict(task=task, run_id=p4a.task_id(task), snapshot=snapshot))
    if len(selected) != 240:
        raise ValueError(f"Expected 240 E2 final snapshots; found {len(selected)}")
    coverage = defaultdict(set)
    for item in selected:
        task = item["task"]
        coverage[(task["parameter"], task["severity"])].add((task["method"], task["seed"]))
    if len(coverage) != 10 or any(len(value) != 24 for value in coverage.values()):
        raise ValueError("E2 condition/method/seed coverage differs")
    return selected, queue, nominal_sha


def checkpoint_inputs(selected, nominal_checkpoint, optimizer_log, nominal_sha):
    import torch

    nominal = torch.load(Path(nominal_checkpoint) / "model.pt", map_location="cpu", weights_only=True)
    model = nominal.get("model")
    if not isinstance(model, dict):
        raise ValueError("Nominal parent has no model state")
    reference = {key.removeprefix("_dynamics."): value for key, value in model.items()
                 if key.startswith("_dynamics.")}
    if not reference:
        raise ValueError("Nominal parent has no dynamics parameters")
    p = sum(value.numel() for value in reference.values())
    log_index = {}
    if optimizer_log:
        for row in read_csv(optimizer_log):
            if row["experiment"] == "e2-shifted" and row["environment_steps"] == "10000":
                key = row["run_id"]
                if key in log_index:
                    raise ValueError(f"Duplicate final optimizer log: {key}")
                log_index[key] = row
    inputs = []
    for number, item in enumerate(selected, 1):
        task, snapshot = item["task"], item["snapshot"]
        payload = torch.load(snapshot, map_location="cpu", weights_only=True)
        if payload.get("checkpoint_sha256") != nominal_sha:
            raise ValueError(f"Snapshot parent mismatch: {snapshot}")
        state = dynamics_state(payload, reference)
        distance = displacement(reference, state)
        logged = log_index.get(item["run_id"])
        logged_norm = float(logged["dynamics_displacement_from_initial"]) if logged else math.nan
        discrepancy = abs(distance-logged_norm) if logged else math.nan
        inputs.append(dict(method=task["method"], training_condition=f'{task["parameter"]}-k{task["severity"]:g}',
                           physical_family=task["parameter"], severity=task["severity"],
                           adaptation_seed=task["seed"], environment_steps=10000,
                           dynamics_dimension=p, displacement_l2=distance,
                           logged_displacement_l2=logged_norm, log_discrepancy_l2=discrepancy,
                           log_discrepancy_relative=discrepancy/max(distance, 1e-12) if logged else math.nan,
                           optimizer_log_present=bool(logged),
                           nominal_model_sha256=nominal_sha, snapshot_sha256=file_sha(snapshot),
                           snapshot_path=str(snapshot.resolve()), run_id=item["run_id"]))
        if number % 24 == 0:
            print(f"CHECKPOINTS {number}/{len(selected)}", flush=True)
    return inputs


def sigma_grid(log10_min=-10, log10_max=3, count=261):
    if count < 2 or log10_min >= log10_max:
        raise ValueError("Invalid sigma grid")
    return [10 ** (log10_min + i * (log10_max-log10_min)/(count-1)) for i in range(count)]


def sweep(inputs, sigmas, radii=RADII, n_values=N_VALUES, delta=DELTA):
    from scipy.stats import chi2

    curves=[]
    best=[]
    for item in inputs:
        distance, p = item["displacement_l2"], item["dynamics_dimension"]
        for rho in radii:
            for n in n_values:
                candidates=[]
                constant=math.log(2*math.sqrt(n)/delta)
                for sigma in sigmas:
                    kl=distance**2/(2*sigma**2)
                    tail=float(chi2.sf((rho/sigma)**2,p))
                    comp=math.sqrt((kl+constant)/(2*n))
                    penalty=comp+tail
                    candidates.append((penalty,sigma,kl,comp,tail))
                    curves.append(dict(run_id=item["run_id"],method=item["method"],
                                       training_condition=item["training_condition"],
                                       adaptation_seed=item["adaptation_seed"],dynamics_dimension=p,
                                       displacement_l2=distance,radius=rho,hypothetical_iid_n=n,
                                       delta=delta,posterior_sigma=sigma,kl=kl,
                                       normalized_complexity=comp,tail_probability=tail,
                                       feasibility_penalty=penalty,pinsker_gate_nonvacuous=penalty<1))
                penalty,sigma,kl,comp,tail=min(candidates)
                best.append(dict(run_id=item["run_id"],method=item["method"],
                                 training_condition=item["training_condition"],
                                 adaptation_seed=item["adaptation_seed"],dynamics_dimension=p,
                                 displacement_l2=distance,radius=rho,hypothetical_iid_n=n,
                                 delta=delta,best_sigma=sigma,best_kl=kl,
                                 best_complexity=comp,best_tail_probability=tail,
                                 min_feasibility_penalty=penalty,
                                 pinsker_gate_nonvacuous=penalty<1,
                                 sigma_at_grid_boundary=sigma in (sigmas[0],sigmas[-1])))
    return curves,best


def summarize(inputs,best):
    groups=defaultdict(list)
    for item in best:
        groups[(item["radius"],item["hypothetical_iid_n"],item["method"])].append(item)
    rows=[]
    for (rho,n,method),items in sorted(groups.items()):
        penalties=[r["min_feasibility_penalty"] for r in items]
        rows.append(dict(radius=rho,hypothetical_iid_n=n,method=method,
                         checkpoint_count=len(items),median_min_penalty=median(penalties),
                         min_penalty=min(penalties),max_penalty=max(penalties),
                         nonvacuous_count=sum(x<1 for x in penalties)))
    return rows


def global_sigma_gate(inputs, radii=RADII, n_values=N_VALUES, delta=DELTA):
    """Sufficient numerical certificate that penalty >= 1 for every sigma > 0.

    Split at tail q=1-c0, where c0 is the zero-KL complexity floor. Above q,
    tail+c0 >= 1. Below q, the chi-square quantile upper-bounds sigma and
    therefore lower-bounds KL and complexity. No posterior samples are used.
    """
    from scipy.stats import chi2

    rows=[]
    for item in inputs:
        distance,p=item["displacement_l2"],item["dynamics_dimension"]
        for rho in radii:
            for n in n_values:
                c0=complexity(0,n,delta)
                if c0>=1:
                    threshold=0.0
                    x_quantile=math.nan
                    kl_lower=0.0
                    complexity_lower=c0
                    certified=True
                else:
                    threshold=1-c0
                    x_quantile=float(chi2.isf(threshold,p))
                    kl_lower=distance**2*x_quantile/(2*rho**2)
                    complexity_lower=complexity(kl_lower,n,delta)
                    certified=complexity_lower>=1
                rows.append(dict(run_id=item["run_id"],method=item["method"],
                                 training_condition=item["training_condition"],
                                 adaptation_seed=item["adaptation_seed"],radius=rho,
                                 hypothetical_iid_n=n,zero_kl_complexity_floor=c0,
                                 tail_threshold=threshold,chi_square_quantile=x_quantile,
                                 lower_kl_if_tail_below_threshold=kl_lower,
                                 lower_complexity_if_tail_below_threshold=complexity_lower,
                                 all_sigma_vacuous_certified=certified))
    return rows

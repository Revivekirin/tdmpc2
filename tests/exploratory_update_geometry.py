#!/usr/bin/env python3
"""Disposable H1 predictor gradient, curvature, and milestone-displacement test.

No optimizer or simulator is constructed.  `audit` uses the standard library;
`run` requires the existing CUDA TD-MPC2 environment.  A saved pair receipt
allows an interrupted run to resume without changing historical results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tdmpc2"))
RESULTS = ROOT / "results/nsgym"
OUTPUT = RESULTS / "exploratory_update_geometry_v1"
NOMINAL = RESULTS / "nominal-server4-20261108-nohup-01/checkpoint-000750000"
BANKS = RESULTS / "physical-severity-750k-v1/frozen"
FAMILIES = ("bthigh_damping", "torso_mass")
METHODS = ("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM")
ADAPT_SEEDS = (42000001, 42000002, 42000003)
EVAL_SEEDS = tuple(range(43000001, 43000021))
MILESTONES = (0, 300, 750, 1500, 2250, 3000)
KIND = "milestone_interval_displacement"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_bytes(rows: list[dict]) -> str:
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def write_new_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def directory(family: str, method: str, seed: int) -> Path:
    if method == "D-Adam":
        return RESULTS / "dynamics-only-750k-v1/runs/fixed-decision" / f"{family}-k1.5-decision-seed{seed}"
    if method == "DQ-Adam":
        return RESULTS / "dynamics-q-750k-v1/runs/fixed-decision" / f"{family}-k1.5-dynamics-q-seed{seed}"
    branch = "d-sam" if method == "D-SAM" else "dq-sam"
    scope = "decision" if method == "D-SAM" else "dynamics-q"
    return RESULTS / "online-sam-grid12-v1" / branch / f"{family}-k1.5-seed{seed}" / f"{family}-k1.5-{scope}-seed{seed}"


def audit_sources() -> tuple[list[dict], list[dict], list[dict], dict]:
    """Validate only existing checkpoints; list every missing requested milestone."""
    meta = json.loads((NOMINAL / "metadata.json").read_text())
    nominal_sha = sha(NOMINAL / "model.pt")
    if (nominal_sha != meta["model_sha256"] or
            sha(NOMINAL / "optimizers.pt") != meta["optimizer_sha256"]):
        raise ValueError("Nominal model/optimizer hashes differ")
    bank_manifest = json.loads((BANKS / "manifest.json").read_text())
    bank_done = json.loads((BANKS / "completion.json").read_text())
    if (bank_manifest["expected_checkpoint_sha256"] != nominal_sha or
            bank_done["status"] != "PASS"):
        raise ValueError("Frozen evaluation-bank provenance differs")
    bank_index = json.loads((BANKS / "dataset_index.json").read_text())
    bank_rows = []
    for row in bank_index:
        c = row["condition"]
        if c.get("parameter") not in FAMILIES or float(c.get("severity", -1)) not in (1.0, 1.5):
            continue
        if (row["source"] != "closed_loop_frozen" or c["schedule"] != "fixed" or
                row["seed"] not in EVAL_SEEDS or sha(BANKS / row["file"]) != row["sha256"]):
            raise ValueError(f"Bank identity/hash differs: {row['file']}")
        bank_rows.append(dict(family=c["parameter"], severity=float(c["severity"]),
                              evaluation_seed=row["seed"], file=row["file"], sha256=row["sha256"]))
    bank_keys = {(r["family"], r["severity"], r["evaluation_seed"]) for r in bank_rows}
    expected_banks = {(f, s, e) for f in FAMILIES for s in (1.0, 1.5) for e in EVAL_SEEDS}
    if len(bank_rows) != 80 or bank_keys != expected_banks:
        raise ValueError("Incomplete/duplicate fixed held-out bank grid")
    rows, pairs = [], []
    for family in FAMILIES:
        for method in METHODS:
            for seed in ADAPT_SEEDS:
                run = directory(family, method, seed)
                manifest_path = run / "manifest.json"
                manifest = json.loads(manifest_path.read_text())
                done = json.loads((run / "completion.json").read_text())
                identity = manifest["identity"]
                if (done.get("status") != "PASS" or identity["parameter"] != family or
                        float(identity["severity"]) != 1.5 or
                        int(identity["adaptation_seed"]) != seed or
                        identity["schedule"] != "fixed" or
                        manifest["checkpoint_sha256"] != nominal_sha):
                    raise ValueError(f"Adaptation-run provenance differs: {run}")
                declared = manifest.get("configuration", {}).get("snapshot_budgets")
                present = []
                manifest_hash = sha(manifest_path)
                for milestone in MILESTONES:
                    path = run / f"snapshot-{milestone:07d}.pt"
                    exists = path.is_file()
                    if exists and declared is not None and milestone not in declared:
                        raise ValueError(f"Snapshot not declared by run manifest: {path}")
                    snapshot_hash = sha(path) if exists else ""
                    rows.append(dict(family=family, method=method, adaptation_seed=seed,
                                     milestone=milestone, status="PRESENT" if exists else "MISSING",
                                     path=str(path), snapshot_sha256=snapshot_hash,
                                     manifest_sha256=manifest_hash,
                                     nominal_sha256=nominal_sha))
                    if exists:
                        present.append((milestone, path, snapshot_hash))
                for (left, lp, lh), (right, rp, rh) in zip(present, present[1:]):
                    missing_inside = [m for m in MILESTONES if left < m < right]
                    index = len(pairs)
                    pairs.append(dict(pair_index=index, family=family, method=method,
                                      adaptation_seed=seed, from_transition=left,
                                      to_transition=right, interval_transitions=right-left,
                                      missing_requested_inside=",".join(map(str, missing_inside)),
                                      displacement_kind=KIND, from_path=str(lp), to_path=str(rp),
                                      from_sha256=lh, to_sha256=rh,
                                      selected_curvature=int(seed == ADAPT_SEEDS[0] and
                                          (method == "D-Adam" or left == 0 and right == 300))))
    if len(rows) != 144 or len(pairs) != 66:
        raise ValueError(f"Unexpected snapshot/pair coverage: {len(rows)}, {len(pairs)}")
    info = dict(status="PARTIAL" if any(r["status"] == "MISSING" for r in rows) else "PASS",
                nominal_model_sha256=nominal_sha, nominal_optimizer_sha256=meta["optimizer_sha256"],
                bank_index_sha256=sha(BANKS / "dataset_index.json"),
                source_sha256=sha(Path(__file__)), requested_snapshots=144,
                available_snapshots=sum(r["status"] == "PRESENT" for r in rows),
                missing_snapshots=sum(r["status"] == "MISSING" for r in rows),
                valid_pairs=len(pairs), selected_curvature_pairs=sum(p["selected_curvature"] for p in pairs),
                evaluation_seeds=list(EVAL_SEEDS), adaptation_seeds=list(ADAPT_SEEDS),
                loss_definition="H1 latent mean squared prediction error over all 20 fixed held-out episodes",
                predictor_coordinates="raw Euclidean, model._dynamics named-parameter order",
                displacement_kind=KIND, no_training=True, no_simulator=True,
                no_optimizer_construction=True, no_replay_writes=True,
                hvp_source="tdmpc2/research/dynamics_shift/geometry_metrics.py:hvp",
                hvp_source_note="Requested gradient_curvature.py is absent in this checkout; geometry_metrics.py is the existing HVP implementation.",
                imported_source_sha256={str(path.relative_to(ROOT)): sha(path) for path in (
                    ROOT / "tdmpc2/research/dynamics_shift/geometry_metrics.py",
                    ROOT / "tdmpc2/research/dynamics_shift/checkpoint_load.py",
                    ROOT / "tdmpc2/research/dynamics_shift/checkpoint_control_runner.py",
                    ROOT / "tdmpc2/research/dynamics_shift/evaluation_bank.py",
                    ROOT / "tdmpc2/common/world_model.py")},
                commands={"audit":"python3 tests/exploratory_update_geometry.py audit",
                          "run":"python -u tests/exploratory_update_geometry.py run",
                          "aggregate":"python tests/exploratory_update_geometry.py aggregate"})
    return rows, bank_rows, pairs, info


def audit(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"New output directory already exists: {output}")
    snapshots, banks, pairs, info = audit_sources()
    output.mkdir(parents=True)
    write_new_csv(output / "snapshot_inventory.csv", snapshots)
    write_new_csv(output / "bank_inventory.csv", banks)
    write_new_csv(output / "pair_inventory.csv", pairs)
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    (output / "FINDINGS.md").write_text(
        "# Exploratory update geometry\n\nNumerical analysis NOT_RUN. "
        f"Audit found {info['available_snapshots']}/144 snapshots and {len(pairs)} "
        "directly observed milestone intervals.\n")
    print(f"{info['status']} audit: snapshots={info['available_snapshots']}/144 "
          f"pairs={len(pairs)} selected_curvature={info['selected_curvature_pairs']}", flush=True)


def cosine(a, b) -> float:
    import torch
    an, bn = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if float(an) == 0 or float(bn) == 0:
        return float("nan")
    return float(torch.dot(a, b) / (an * bn))


def chunks(model, bank_records: list[dict], bank_data: dict, device, batch_size: int):
    """Cache frozen encodings; model.next is evaluated only by the loss closure."""
    import torch
    result = []
    dtype = next(model._dynamics.parameters()).dtype
    with torch.no_grad():
        for row in bank_records:
            bank = bank_data[row["sha256"]]
            obs, actions = bank["observations"], bank["actions"]
            if len(obs) != len(actions) + 1 or len(actions) < 3:
                raise ValueError("Episode boundary or H3 window alignment differs")
            for start in range(0, len(actions), batch_size):
                stop = min(start + batch_size, len(actions))
                z = model.encode(torch.as_tensor(obs[start:stop], dtype=dtype,
                                                 device=device), None).detach()
                target = model.encode(torch.as_tensor(obs[start+1:stop+1], dtype=dtype,
                                                      device=device), None).detach()
                action = torch.as_tensor(actions[start:stop], dtype=dtype, device=device)
                result.append((z, action, target, stop-start))
    if sum(row[3] for row in result) != sum(len(bank_data[r["sha256"]]["actions"]) for r in bank_records):
        raise ValueError("Chunked H1 transition coverage differs")
    return result


def score(model, parts) -> float:
    import torch
    total = sum(p[3] for p in parts)
    value = 0.0
    with torch.no_grad():
        for z, a, target, count in parts:
            value += float((model.next(z, a, None) - target).square().mean()) * count / total
    return value


def derivative(model, params, parts, *, vector=None):
    """Weighted chunk gradients/HVPs for the exact full-bank mean loss."""
    import torch
    from research.dynamics_shift.geometry_metrics import gradient, hvp
    total = sum(p[3] for p in parts)
    answer = torch.zeros(sum(p.numel() for p in params), device=params[0].device,
                         dtype=params[0].dtype)
    for z, a, target, count in parts:
        loss = lambda z=z, a=a, target=target: (model.next(z, a, None) - target).square().mean()
        term = gradient(loss, params) if vector is None else hvp(loss, params, vector)
        answer.add_(term.detach(), alpha=count / total)
    if not torch.isfinite(answer).all():
        raise ValueError("Nonfinite gradient or HVP")
    return answer


def hvp_check(model, params, part, direction) -> float:
    """Directional finite-difference check on one fixed chunk (float32)."""
    import torch
    from research.dynamics_shift.geometry_metrics import gradient, hvp, temporary_perturbation
    z, a, target, _ = part
    loss = lambda: (model.next(z, a, None) - target).square().mean()
    unit = direction / direction.norm()
    exact = hvp(loss, params, unit)
    step = 1e-3
    with temporary_perturbation(params, step * unit):
        plus = gradient(loss, params).detach()
    with temporary_perturbation(params, -step * unit):
        minus = gradient(loss, params).detach()
    fd = (plus - minus) / (2 * step)
    return float((exact - fd).norm() / max(float(exact.norm()), 1e-12))


def measure_pair(pair: dict, bank_rows: list[dict], bank_data: dict, batch_size: int,
                 reference_state: dict) -> tuple[dict, list[dict], list[dict]]:
    import torch
    from research.dynamics_shift.checkpoint_control_runner import load_agent, _state_digest
    from research.dynamics_shift.checkpoint_load import compare_model_states
    from research.dynamics_shift.geometry_metrics import flat, gradient

    agent = load_agent(Path(pair["from_path"]), NOMINAL)
    successor = load_agent(Path(pair["to_path"]), NOMINAL)
    model, next_model = agent.model, successor.model
    mutable = (("_dynamics.",) if pair["method"].startswith("D-") else
               ("_dynamics.", "_Qs.", "_target_Qs_params.", "_detach_Qs_params."))
    for item in (model, next_model):
        comparison = compare_model_states(reference_state, item.state_dict(), mutable)
        if not comparison["compatible"] or not comparison["frozen_unchanged"]:
            raise ValueError(f"Frozen module or architecture changed: {comparison}")
    before, next_before = _state_digest(model.state_dict()), _state_digest(next_model.state_dict())
    named = list(model._dynamics.named_parameters())
    next_named = list(next_model._dynamics.named_parameters())
    if [name for name, _ in named] != [name for name, _ in next_named]:
        raise ValueError("Predictor parameter ordering differs between milestones")
    params = [value for _, value in named]
    next_params = [value for _, value in next_named]
    u = flat([b.detach() - a.detach() for a, b in zip(params, next_params)])
    if u.numel() != sum(p.numel() for p in params) or not torch.isfinite(u).all():
        raise ValueError("Invalid predictor displacement")
    for p in params:
        p.requires_grad_(True)
    law = {}
    curv, taylor = [], []
    for role, severity in (("nominal", 1.0), ("shifted", 1.5)):
        selected = [r for r in bank_rows if r["family"] == pair["family"] and
                    float(r["severity"]) == severity]
        if len(selected) != 20 or [int(r["evaluation_seed"]) for r in selected] != list(EVAL_SEEDS):
            raise ValueError("Nominal/shifted evaluation seeds differ")
        parts = chunks(model, selected, bank_data, agent.device, batch_size)
        baseline = score(model, parts)
        measured_next = score(next_model, parts)
        g = derivative(model, params, parts)
        z0, a0, target0, _ = parts[0]
        first_chunk_loss = lambda: (model.next(z0, a0, None) - target0).square().mean()
        repeat1 = gradient(first_chunk_loss, params).detach()
        repeat2 = gradient(first_chunk_loss, params).detach()
        deterministic_error = float((repeat1 - repeat2).abs().max())
        if deterministic_error > 1e-9:
            raise ValueError(f"Repeated fixed-bank gradient differs: {deterministic_error}")
        law[role] = dict(loss_before=baseline, loss_after=measured_next,
                         measured_change=measured_next-baseline, gradient=g,
                         grad_norm=float(g.norm()), first_order=float(torch.dot(g, u)),
                         alignment=cosine(g, u), deterministic_max_abs=deterministic_error,
                         bank_set_sha256=hashlib.sha256("".join(r["sha256"] for r in selected).encode()).hexdigest())
        if int(pair["selected_curvature"]):
            hu = derivative(model, params, parts, vector=u)
            b = 0.5 * float(torch.dot(u, hu))
            check = hvp_check(model, params, parts[0], u) if float(u.norm()) > 0 else float("nan")
            a, c = law[role]["first_order"], law[role]["measured_change"]
            param_norm = float(flat([p.detach() for p in params]).norm())
            ratio = float(u.norm()) / max(param_norm, 1e-12)
            common = dict(pair_index=pair["pair_index"], family=pair["family"],
                          method=pair["method"], adaptation_seed=pair["adaptation_seed"],
                          from_transition=pair["from_transition"], to_transition=pair["to_transition"],
                          displacement_kind=KIND, law=role)
            curv.append({**common, "directional_curvature":b, "hvp_norm":float(hu.norm()),
                         "hvp_fd_relative_error":check,
                         "hvp_check":"PASS" if math.isfinite(check) and check <= .1 else "WARN",
                         "displacement_to_parameter_norm":ratio,
                         "large_displacement_warning":int(ratio > .01)})
            taylor.append({**common, "first_order_term":a, "second_order_term":b,
                           "measured_loss_change":c, "taylor_prediction":a+b,
                           "taylor_residual":c-a-b, "first_order_residual":c-a,
                           "large_displacement_warning":int(ratio > .01)})
    gn, gs = law["nominal"]["gradient"], law["shifted"]["gradient"]
    row = dict(pair_index=pair["pair_index"], family=pair["family"],
               method=pair["method"], adaptation_seed=pair["adaptation_seed"],
               from_transition=pair["from_transition"], to_transition=pair["to_transition"],
               interval_transitions=pair["interval_transitions"],
               missing_requested_inside=pair["missing_requested_inside"],
               displacement_kind=KIND, displacement_norm=float(u.norm()),
               grad_nom_norm=law["nominal"]["grad_norm"],
               grad_shift_norm=law["shifted"]["grad_norm"], grad_cosine=cosine(gn, gs),
               dot_grad_nom_u=law["nominal"]["first_order"],
               dot_grad_shift_u=law["shifted"]["first_order"],
               cosine_grad_nom_u=law["nominal"]["alignment"],
               cosine_grad_shift_u=law["shifted"]["alignment"],
               nominal_loss_before=law["nominal"]["loss_before"],
               nominal_loss_after=law["nominal"]["loss_after"],
               shifted_loss_before=law["shifted"]["loss_before"],
               shifted_loss_after=law["shifted"]["loss_after"],
               measured_nominal_loss_change=law["nominal"]["measured_change"],
               measured_shifted_loss_change=law["shifted"]["measured_change"],
               nominal_bank_set_sha256=law["nominal"]["bank_set_sha256"],
               shifted_bank_set_sha256=law["shifted"]["bank_set_sha256"],
               gradient_repeat_max_abs=max(law["nominal"]["deterministic_max_abs"],
                                           law["shifted"]["deterministic_max_abs"]),
               from_sha256=pair["from_sha256"], to_sha256=pair["to_sha256"])
    if _state_digest(model.state_dict()) != before or _state_digest(next_model.state_dict()) != next_before:
        raise ValueError("Read-only geometry analysis changed model state")
    return row, curv, taylor


def run(output: Path, batch_size: int) -> None:
    import torch
    from research.dynamics_shift.checkpoint_load import resolved_model_state
    from research.dynamics_shift.evaluation_bank import load_trajectory

    info = json.loads((output / "manifest.json").read_text())
    if sha(Path(__file__)) != info["source_sha256"]:
        raise ValueError("Analysis code changed since audit")
    for relative, expected in info["imported_source_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Imported evaluation source changed since audit: {relative}")
    snapshots, banks, pairs, current = audit_sources()
    if (current["nominal_model_sha256"] != info["nominal_model_sha256"] or
            [r["snapshot_sha256"] for r in snapshots] !=
            [r["snapshot_sha256"] for r in read_csv(output / "snapshot_inventory.csv")]):
        raise ValueError("Checkpoint provenance changed since audit")
    nominal_payload = torch.load(NOMINAL / "model.pt", map_location="cpu", weights_only=True)
    reference_state = resolved_model_state(nominal_payload)
    bank_data = {}
    for row in banks:
        record = dict(file=row["file"], sha256=row["sha256"], seed=int(row["evaluation_seed"]),
                      condition=dict(parameter=row["family"], severity=float(row["severity"]),
                                     schedule="fixed"))
        bank_data[row["sha256"]] = load_trajectory(BANKS, record)
    receipts = output / "measurements"
    receipts.mkdir(exist_ok=True)
    started = time.perf_counter()
    for i, pair in enumerate(pairs, 1):
        name = f"pair-{i-1:03d}"
        path, receipt = receipts / f"{name}.json", receipts / f"{name}.sha256"
        if path.exists():
            if not receipt.is_file() or sha(path) != receipt.read_text().strip():
                raise ValueError(f"Completed pair receipt changed: {name}")
            saved = json.loads(path.read_text())
            if (saved["alignment"]["from_sha256"] != pair["from_sha256"] or
                    saved["alignment"]["to_sha256"] != pair["to_sha256"]):
                raise ValueError(f"Pair checkpoint identity changed: {name}")
            print(f"SKIP PASS {i}/{len(pairs)} {name}", flush=True)
            continue
        alignment, curvature, taylor = measure_pair(pair, banks, bank_data, batch_size, reference_state)
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(dict(alignment=alignment, curvature=curvature,
                                        taylor=taylor), indent=2) + "\n")
        os.replace(temp, path)
        receipt.write_text(sha(path) + "\n")
        print(f"EVAL {i}/{len(pairs)} {pair['family']} {pair['method']} seed={pair['adaptation_seed']} "
              f"{pair['from_transition']}->{pair['to_transition']}", flush=True)
    info["runtime_seconds"] = time.perf_counter() - started
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    aggregate(output)


def aggregate(output: Path) -> None:
    info = json.loads((output / "manifest.json").read_text())
    pairs = read_csv(output / "pair_inventory.csv")
    alignment, curvature, taylor = [], [], []
    for i, pair in enumerate(pairs):
        name = f"pair-{i:03d}"
        path, receipt = output / "measurements" / f"{name}.json", output / "measurements" / f"{name}.sha256"
        if not path.is_file() or not receipt.is_file() or sha(path) != receipt.read_text().strip():
            raise ValueError(f"Missing/altered pair measurement: {name}")
        data = json.loads(path.read_text())
        if (data["alignment"]["from_sha256"] != pair["from_sha256"] or
                data["alignment"]["to_sha256"] != pair["to_sha256"]):
            raise ValueError("Pair-to-inventory provenance differs")
        alignment.append(data["alignment"])
        curvature.extend(data["curvature"])
        taylor.extend(data["taylor"])
    if len(alignment) != 66 or len(curvature) != 12 or len(taylor) != 12:
        raise ValueError("Incomplete gradient/curvature coverage")
    for name, rows in (("gradient_alignment", alignment),
                       ("directional_curvature", curvature), ("taylor_validation", taylor)):
        path = output / f"{name}.csv"
        if path.exists():
            if path.read_text() != csv_bytes(rows):
                raise ValueError(f"Existing {name} table differs")
        else:
            write_new_csv(path, rows)
    render(output, alignment, taylor)
    info.update(status="PARTIAL" if info["missing_snapshots"] else "PASS",
                measured_pairs=len(alignment), curvature_rows=len(curvature),
                hvp_check_pass=sum(r["hvp_check"] == "PASS" for r in curvature),
                hvp_check_warn=sum(r["hvp_check"] != "PASS" for r in curvature),
                no_parameter_updates_verified=True, figures_png=5,
                alignment_sha256=sha(output / "gradient_alignment.csv"),
                curvature_sha256=sha(output / "directional_curvature.csv"),
                taylor_sha256=sha(output / "taylor_validation.csv"))
    (output / "FINDINGS.md").write_text(findings(alignment, curvature, taylor, info))
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{info['status']} measured={len(alignment)}/66 curvature={len(curvature)} "
          f"HVP_PASS={info['hvp_check_pass']}/12", flush=True)


def render(output: Path, rows: list[dict], taylor: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    colors = {"D-Adam":"#1f77b4", "D-SAM":"#ff7f0e", "DQ-Adam":"#2ca02c", "DQ-SAM":"#d62728"}
    markers = {42000001:"o", 42000002:"s", 42000003:"^"}
    def save(fig, name):
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            path = figures / f"{name}.{suffix}"
            if not path.exists():
                fig.savefig(path, dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for r in rows:
        ax.scatter(float(r["dot_grad_nom_u"]), float(r["dot_grad_shift_u"]),
                   color=colors[r["method"]], marker=markers[int(r["adaptation_seed"])],
                   alpha=.75, label=r["method"])
    ax.axhline(0, color="gray", linewidth=.8); ax.axvline(0, color="gray", linewidth=.8)
    ax.set(xlabel="g_nom · u", ylabel="g_shift · u", title="H1 gradient alignment | seed markers")
    ax.text(.02,.98,"Upper left: nominal decrease, shifted increase\nLower right: nominal increase, shifted decrease",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.legend(*dedup_legend(ax), fontsize=8)
    save(fig, "01_gradient_alignment")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for role, ax in zip(("nominal", "shifted"), axes):
        for r in rows:
            ax.scatter(float(r[f"dot_grad_{'nom' if role == 'nominal' else 'shift'}_u"]),
                       float(r[f"measured_{role}_loss_change"]),
                       color=colors[r["method"]], marker=markers[int(r["adaptation_seed"])], alpha=.7)
        ax.axhline(0,color="gray",linewidth=.7); ax.axvline(0,color="gray",linewidth=.7)
        ax.set(xlabel="First-order g · u", ylabel="Measured loss change", title=role)
    fig.suptitle("H1 first-order prediction versus measured milestone change")
    save(fig, "02_first_order_vs_measured")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for role, ax in zip(("nominal", "shifted"), axes):
        for r in taylor:
            if r["law"] == role:
                ax.scatter(float(r["taylor_prediction"]), float(r["measured_loss_change"]),
                           color=colors[r["method"]], marker=markers[int(r["adaptation_seed"])], s=60)
        ax.axhline(0,color="gray",linewidth=.7); ax.axvline(0,color="gray",linewidth=.7)
        ax.set(xlabel="A + B", ylabel="Measured C", title=role)
    fig.suptitle("Selected H1 second-order Taylor checks; large intervals may invalidate Taylor")
    save(fig, "03_taylor_vs_measured")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for fi, family in enumerate(FAMILIES):
        for si, scope in enumerate(("D-", "DQ-")):
            ax = axes[fi, si]
            for method in METHODS:
                if not method.startswith(scope):
                    continue
                for seed in ADAPT_SEEDS:
                    points = sorted((r for r in rows if r["family"] == family and
                                     r["method"] == method and int(r["adaptation_seed"]) == seed),
                                    key=lambda r: int(r["to_transition"]))
                    if not points:
                        continue
                    x = [int(r["to_transition"]) for r in points]
                    for field, linestyle in (("cosine_grad_nom_u", "-"),
                                             ("cosine_grad_shift_u", "--"), ("grad_cosine", ":")):
                        ax.plot(x, [float(r[field]) for r in points], color=colors[method],
                                marker=markers[seed], linestyle=linestyle, alpha=.65,
                                label=f"{method} {seed} {field}")
            ax.axhline(0,color="gray",linewidth=.7)
            ax.set(title=f"{family} {scope} | missing Adam intervals omitted",
                   xlabel="Interval end transition", ylabel="Cosine")
    fig.suptitle("H1 gradient/displacement alignment; solid nominal, dashed shifted, dotted g_nom/g_shift")
    save(fig, "04_cosines_over_milestones")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for fi, family in enumerate(FAMILIES):
        for si, scope in enumerate(("D-", "DQ-")):
            ax = axes[fi, si]
            subset = [r for r in rows if r["family"] == family and r["method"].startswith(scope)]
            for r in subset:
                ax.scatter(int(r["to_transition"]), float(r["measured_nominal_loss_change"]),
                           color=colors[r["method"]], marker=markers[int(r["adaptation_seed"])],
                           label=r["method"], alpha=.8)
            ax.axhline(0,color="gray",linewidth=.7)
            ax.set(title=f"{family} {scope}", xlabel="Interval end transition",
                   ylabel="Measured nominal H1 Δloss")
            if scope == "DQ-":
                ax.text(.02,.95,"DQ-Adam: no pair (final snapshot only)",
                        transform=ax.transAxes, va="top", fontsize=8)
            else:
                ax.text(.02,.95,"D-Adam: 0→3000 only; intervals unmatched",
                        transform=ax.transAxes, va="top", fontsize=8)
            if subset:
                ax.legend(*dedup_legend(ax), fontsize=8)
    fig.suptitle("Observed Adam/SAM milestone intervals; no single-step or matched-interval claim")
    save(fig, "05_adam_sam_observed_intervals")


def dedup_legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    return list(unique.values()), list(unique)


def findings(rows: list[dict], curvature: list[dict], taylor: list[dict], info: dict) -> str:
    text = ["# Gradient–curvature–actual displacement: exploratory H1 analysis", "",
            f"**{info['status']}**: {len(rows)} observed milestone interval displacements; "
            f"{info['missing_snapshots']} requested snapshots missing. This is not single-step optimizer geometry.", ""]
    for family in FAMILIES:
        text += [f"## {family} ×1.5", ""]
        for method in METHODS:
            subset = [r for r in rows if r["family"] == family and r["method"] == method]
            trade = sum(float(r["measured_nominal_loss_change"]) > 0 and
                        float(r["measured_shifted_loss_change"]) < 0 for r in subset)
            first = sum((float(r["dot_grad_nom_u"]) > 0) ==
                        (float(r["measured_nominal_loss_change"]) > 0) for r in subset)
            text.append(f"- {method}: {len(subset)} available intervals; measured nominal-up/shifted-down "
                        f"{trade}; nominal first-order sign agrees with measured sign {first}/{len(subset)}."
                        if subset else f"- {method}: 0 intervals; no displacement comparison possible.")
        text.append("")
    for role in ("nominal", "shifted"):
        selected = [r for r in taylor if r["law"] == role]
        checks = [r for r in curvature if r["law"] == role]
        a = statistics.fmean(abs(float(r["first_order_residual"])) for r in selected)
        ab = statistics.fmean(abs(float(r["taylor_residual"])) for r in selected)
        text.append(f"Selected {role} curvature intervals: mean |C−A|={a:.6g}, "
                    f"mean |C−(A+B)|={ab:.6g}; HVP checks PASS "
                    f"{sum(r['hvp_check']=='PASS' for r in checks)}/{len(checks)} "
                    "(see directional_curvature.csv for numerical residuals).")
    text += ["", "Curvature is measured at the interval start. Large displacement and Taylor residuals "
             "can reflect higher-order behavior; they do not by themselves identify optimizer failure. "
             "The D-Adam 0→3000 interval is not matched to D-SAM's shorter intervals, and DQ-Adam "
             "has no available pair. Adam/SAM differences are descriptive only. H1 fixed-bank "
             "prediction geometry is not a closed-loop control or global sharpness result.", ""]
    return "\n".join(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "run", "aggregate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.phase == "audit":
        audit(args.output)
    elif args.phase == "run":
        if args.batch_size < 1:
            raise ValueError("Batch size must be positive")
        run(args.output, args.batch_size)
    else:
        aggregate(args.output)


if __name__ == "__main__":
    main()

"""Fixed predictor paths and calibrated loss matching for HalfCheetah follow-ups.

The geometry is supplied by PredictorGeometry; this module never defines a new norm.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from .checkpoints import file_sha256, state_hash
from .flatness import predictor_perturbation
from .flatness_evaluation import score_bank

RADII = (0., .0001, .0003, .0006, .001, .002, .003)
PATHS = ("random_plus", "random_minus", "optimized_shifted")
MATCH_DIRECTIONS = ("optimized_nominal", "optimized_shifted")
SEEDS = tuple(range(43000007, 43000012))
PRIOR_SOURCE_SHA256 = "8117d0f47c48ce36e874955ac37d259fa0e1c1f0a820ae15ad80f324d864cfe2"


def write_json(path: Path, data: dict) -> None:
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def plan_hash(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def scaled_direction(geometry, model, tensors: dict, radius: float):
    """Rescale saved rho=.003 tensors along their exact fixed path."""
    if radius < 0 or not math.isfinite(radius) or radius > .003:
        raise ValueError("Radius outside saved-direction contract")
    params = geometry.parameters(model)
    if set(tensors) != set(geometry.names):
        raise ValueError("Saved predictor tensor layout differs")
    saved = tuple(tensors[name].to(device=p.device, dtype=p.dtype)
                  for name, p in zip(geometry.names, params))
    old = geometry.verify(saved, .003, boundary=True)
    result = saved if radius == .003 else tuple(
        (x.double() * (radius / old)).to(x.dtype) for x in saved)
    geometry.verify(result, radius, boundary=True)
    if radius == 0 and any(torch.count_nonzero(x) for x in result):
        raise AssertionError("Zero-radius path is not identity")
    return result


def layer_norms(geometry, delta) -> list[float]:
    return [float(d.detach().double().norm()) / scale
            for d, scale in zip(delta, geometry.scales)]


def intervention_hash(geometry, delta) -> str:
    return state_hash({name: tensor for name, tensor in zip(geometry.names, delta)})


def fixed_bank_delta(model, geometry, bank: Path, bank_sha: str, delta, radius: float):
    base = score_bank(model, bank, bank_sha).latent_mse
    with predictor_perturbation(model, geometry, delta, radius):
        perturbed = score_bank(model, bank, bank_sha).latent_mse
    return base, perturbed, perturbed - base


def verified_prior(root: Path, first_order_sha: str, bank_index_sha: str,
                   checkpoint_shas: dict, perturbation_shas: dict,
                   bank_shas: dict) -> tuple[list[dict], dict]:
    """Require the exact complete original 160-episode grid before row reuse."""
    done = json.loads((root / "completion.json").read_text())
    if (done.get("status") != "PASS" or done.get("episodes_executed") != 160 or
            done.get("source_sha256") != PRIOR_SOURCE_SHA256 or
            done.get("first_order_completion_sha256") != first_order_sha or
            done.get("bank_index_sha256") != bank_index_sha or
            file_sha256(root / "episodes.csv") != done.get("csv_sha256") or
            any(file_sha256(root / name) != sha for name, sha in done["report"].items())):
        raise ValueError("Previous control run provenance is incomplete or altered")
    rows = list(csv.DictReader((root / "episodes.csv").open()))
    if len(rows) != 160:
        raise ValueError("Previous control row count differs")
    seen = set()
    expected_directions = {"baseline", *PATHS}
    for row in rows:
        model, condition, seed, kind = (row["model"], row["condition"],
                                        int(row["evaluation_seed"]), row["direction"])
        key = model, condition, seed, kind
        if (key in seen or model not in checkpoint_shas or condition not in ("nominal", "shifted")
                or seed not in SEEDS or kind not in expected_directions):
            raise ValueError("Previous control key inventory differs")
        seen.add(key)
        if (row["checkpoint_sha256"] != checkpoint_shas[model] or
                row["prediction_bank_sha256"] != bank_shas[(condition, seed)] or
                row["perturbation_tensor_sha256"] !=
                    ("" if kind == "baseline" else perturbation_shas[(model, kind)]) or
                float(row["radius"]) != (0. if kind == "baseline" else .003) or
                int(row["episode_length"]) != 1000 or
                abs(float(row["paired_delta_return"]) -
                    (float(row["episode_return"]) - float(row["baseline_return"]))) > 1e-8):
            raise ValueError("Previous control row provenance differs")
    for model in checkpoint_shas:
        for condition in ("nominal", "shifted"):
            for seed in SEEDS:
                group = [r for r in rows if (r["model"], r["condition"],
                         int(r["evaluation_seed"])) == (model, condition, seed)]
                if (len(group) != 4 or {r["direction"] for r in group} != expected_directions or
                        len({r["initial_observation_sha256"] for r in group}) != 1):
                    raise ValueError("Previous control pairing differs")
                baseline = next(r for r in group if r["direction"] == "baseline")
                if any(abs(float(r["baseline_return"]) - float(baseline["episode_return"])) > 1e-8
                       or abs(float(r["fixed_bank_base_loss"]) -
                              float(baseline["fixed_bank_base_loss"])) > 1e-10
                       or abs(float(r["applied_damping"]) -
                              (6. if condition == "nominal" else 12.)) > 1e-8
                       for r in group):
                    raise ValueError("Previous baseline, bank, or physics pairing differs")
    return rows, done


def noncollapsed_ceiling(rows: list[dict], model: str, condition: str,
                         *, retention: float = .9, seed_floor: float = .5) -> float:
    """Largest contiguous E1 optimized-path radius with prespecified retention."""
    values = [r for r in rows if r["model"] == model and r["condition"] == condition
              and r["direction"] == "optimized_shifted"]
    ceiling = 0.
    for radius in RADII[1:]:
        group = [r for r in values if float(r["radius"]) == radius and r["status"] == "PASS"]
        if len(group) != len(SEEDS):
            break
        base = sum(float(r["baseline_return"]) for r in group) / len(group)
        ret = sum(float(r["episode_return"]) for r in group) / len(group)
        if base <= 0 or ret < retention * base or any(
                float(r["episode_return"]) < seed_floor * float(r["baseline_return"])
                for r in group):
            break
        ceiling = radius
    return ceiling


def match_calibration(curves: dict[str, list[tuple[float, float]]],
                      *, max_radius: float, fraction: float = .5,
                      minimum_epsilon: float = 1e-6):
    """Choose two calibration-only increasing branches and a common epsilon."""
    if not 0 < fraction < 1:
        raise ValueError("Matching fraction must be inside (0,1)")
    branches = {}
    for name, points in curves.items():
        points = sorted((float(r), float(v)) for r, v in points if r <= max_radius)
        branch = [points[0]] if points and points[0][0] == 0 else []
        for point in points[1:]:
            if not branch or point[0] <= branch[-1][0] or point[1] <= branch[-1][1]:
                break
            branch.append(point)
        if len(branch) >= 2 and branch[-1][1] > 0:
            branches[name] = branch
    if len(branches) < 2:
        return dict(status="NO_OVERLAP", reason="Fewer than two increasing positive branches")
    directions = tuple(name for name in MATCH_DIRECTIONS if name in branches)
    if len(directions) != 2:
        return dict(status="NO_OVERLAP", reason="Prespecified direction pair does not overlap")
    epsilon = fraction * min(branches[name][-1][1] for name in directions)
    if epsilon < minimum_epsilon:
        return dict(status="NO_OVERLAP", reason="Common loss increase below prespecified resolution")
    intervals = {}
    for name in directions:
        branch = branches[name]
        intervals[name] = next((a[0], b[0]) for a, b in zip(branch, branch[1:])
                               if a[1] <= epsilon <= b[1])
    return dict(status="ELIGIBLE", epsilon=epsilon, directions=directions,
                intervals=intervals, max_radius=max_radius)


def bisect_match(measure, interval: tuple[float, float], epsilon: float,
                 *, tolerance: float, iterations: int = 25):
    """Bracketed calibration-loss solve; never sees evaluation returns."""
    low, high = interval
    a, b = measure(low), measure(high)
    if not (a <= epsilon <= b):
        return dict(status="NO_OVERLAP", reason="Calibration target is not bracketed")
    best = min(((abs(a-epsilon), low, a), (abs(b-epsilon), high, b)))
    for _ in range(iterations):
        mid = (low + high) / 2
        value = measure(mid)
        best = min(best, (abs(value-epsilon), mid, value))
        if best[0] <= tolerance:
            break
        if value < epsilon:
            low = mid
        else:
            high = mid
    return dict(status="MATCHED" if best[0] <= tolerance else "OUT_OF_TOLERANCE",
                radius=best[1], achieved=best[2], error=best[0], tolerance=tolerance)


def validate_heldout_match(epsilon: float, by_direction: dict[str, list[float]]) -> dict:
    """Judge pair equality on independent held-out banks, recording target drift."""
    if epsilon <= 0 or set(by_direction) != set(MATCH_DIRECTIONS) or any(
            len(values) != 5 or not all(math.isfinite(x) for x in values)
            for values in by_direction.values()):
        raise ValueError("Expected positive target and two five-bank validation sets")
    means = {name:sum(values)/5 for name,values in by_direction.items()}
    pair_tolerance = max(2e-7, .10*min(means.values()))
    pair_error = abs(means[MATCH_DIRECTIONS[0]]-means[MATCH_DIRECTIONS[1]])
    status = ("MATCHED" if all(value >= 1e-6 for value in means.values()) and
              pair_error <= pair_tolerance
              else "OUT_OF_TOLERANCE")
    return dict(status=status, means=means, target_drift={name: value-epsilon
                for name,value in means.items()}, pair_error=pair_error,
                pair_tolerance=pair_tolerance, minimum_positive_increase=1e-6)

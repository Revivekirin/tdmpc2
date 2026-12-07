"""Aggregation primitives that preserve adaptation and evaluation seed levels."""

from __future__ import annotations

from collections import defaultdict
import math
from statistics import mean, stdev
from typing import Any, Iterable


def irregular_auc(points: Iterable[tuple[int, float]]) -> float:
    ordered = sorted(points)
    if len(ordered) < 2 or len({step for step, _ in ordered}) != len(ordered):
        raise ValueError("AUC requires at least two distinct snapshot budgets")
    if any(not math.isfinite(value) for _, value in ordered):
        raise ValueError("AUC contains nonfinite values")
    return sum((right_step - left_step) * (left_value + right_value) / 2
               for (left_step, left_value), (right_step, right_value)
               in zip(ordered, ordered[1:]))


def matched_budget_auc(first: Iterable[tuple[int, float]],
                       second: Iterable[tuple[int, float]]) -> dict[str, float]:
    """Compare only observed budgets shared by both methods."""
    left = dict(first)
    right = dict(second)
    common = sorted(left.keys() & right.keys())
    if len(common) < 2:
        raise ValueError("At least two shared budgets are required")
    return dict(first_auc=irregular_auc((step, left[step]) for step in common),
                second_auc=irregular_auc((step, right[step]) for step in common),
                first_budget=common[0], last_budget=common[-1],
                matched_budget_count=len(common))


def time_to_recovery(points: Iterable[tuple[int, float]], threshold: float
                     ) -> dict[str, Any]:
    ordered = sorted(points)
    if not ordered or not math.isfinite(threshold):
        raise ValueError("Recovery requires observed budgets and finite threshold")
    recovered = next((step for step, value in ordered if value >= threshold), None)
    return dict(recovery_budget=recovered, censored=recovered is None,
                observed_through=ordered[-1][0], threshold=threshold)


def factorial_contrast(cells: dict[tuple[bool, bool], float]) -> dict[str, Any]:
    """Two-factor contrast only when all four matched cells exist."""
    required = {(False, False), (True, False), (False, True), (True, True)}
    missing = sorted(required - cells.keys())
    if missing:
        return dict(status="MISSING", missing_cells=missing,
                    first_main=None, second_main=None, interaction=None)
    a, b, c, d = (cells[False, False], cells[True, False],
                  cells[False, True], cells[True, True])
    return dict(status="PASS", missing_cells=[],
                first_main=((b - a) + (d - c)) / 2,
                second_main=((c - a) + (d - b)) / 2,
                interaction=d - c - b + a)


def summarize_control(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average evaluation episodes within each adaptation seed before across-seed stats."""
    episodes: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in records:
        key = (row["comparison_group"], row["method"], row["shift_parameter"], row["shift_value"],
               row["environment_steps"], row.get("optimizer_steps"), row["evaluation_environment"],
               row["adaptation_seed"])
        value = float(row["episode_return"])
        if not math.isfinite(value):
            raise ValueError("Nonfinite episode return")
        episodes[key].append(value)
    groups: dict[tuple[Any, ...], list[tuple[Any, float, int]]] = defaultdict(list)
    for key, values in episodes.items():
        groups[key[:-1]].append((key[-1], mean(values), len(values)))
    result = []
    for key, seeds in sorted(groups.items(), key=str):
        values = [value for _, value, _ in seeds]
        result.append(dict(zip(
            ("comparison_group", "method", "shift_parameter", "shift_value", "environment_steps",
             "optimizer_steps",
             "evaluation_environment"), key),
            adaptation_seed_count=len(seeds), evaluation_episode_count=sum(x[2] for x in seeds),
            mean_return=mean(values), adaptation_seed_sd=stdev(values) if len(values) > 1 else None,
            adaptation_seed_means={str(seed): value for seed, value, _ in seeds}))
    return result


def paired_method_differences(records: Iterable[dict[str, Any]],
                              first: str, second: str) -> list[dict[str, Any]]:
    """Pair only exactly matched condition, adaptation seed, budget and evaluation seed."""
    keys = ("comparison_group", "shift_parameter", "shift_value", "adaptation_seed",
            "environment_steps", "optimizer_steps", "evaluation_environment", "evaluation_seed")
    indexed = {}
    for row in records:
        key = (row["method"],) + tuple(row.get(field) for field in keys)
        if key in indexed:
            raise ValueError("Duplicate paired identity; split cohorts before comparing")
        indexed[key] = float(row["episode_return"])
    result = []
    for key, value in indexed.items():
        if key[0] != first:
            continue
        counterpart = (second,) + key[1:]
        if counterpart not in indexed:
            continue
        result.append(dict(zip(keys, key[1:]), first_method=first, second_method=second,
                           second_minus_first=indexed[counterpart] - value))
    return sorted(result, key=str)


def summarize_prediction(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average bank samples within an adaptation seed, then across seeds."""
    samples: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in records:
        key = (row["comparison_group"], row["method"], row["shift_parameter"], row["shift_value"],
               row["environment_steps"], row.get("optimizer_steps"), row["bank_condition"],
               row["horizon"], row["adaptation_seed"])
        value = float(row["latent_mse"])
        if not math.isfinite(value):
            raise ValueError("Nonfinite prediction error")
        samples[key].append(value)
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for key, values in samples.items():
        groups[key[:-1]].append(mean(values))
    return [dict(zip(("comparison_group", "method", "shift_parameter", "shift_value",
                      "environment_steps", "optimizer_steps", "bank_condition", "horizon"), key),
                 adaptation_seed_count=len(values), mean_latent_mse=mean(values),
                 adaptation_seed_sd=stdev(values) if len(values) > 1 else None)
            for key, values in sorted(groups.items(), key=str)]

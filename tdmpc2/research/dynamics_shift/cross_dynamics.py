"""Pure, read-only measurements for final-snapshot cross-dynamics evaluation."""

from __future__ import annotations

import math
import numpy as np


def discounted_return_to_go(rewards, discount: float):
    """Unbootstrapped finite-episode G_t; truncation has zero terminal value."""
    values = np.asarray(rewards, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite reward trajectory")
    if not 0 <= discount <= 1 or not math.isfinite(discount):
        raise ValueError("Invalid discount")
    result = np.empty_like(values)
    running = 0.
    for index in range(len(values) - 1, -1, -1):
        running = float(values[index]) + discount * running
        result[index] = running
    return result


def q_diagnostics(predicted, realized):
    q = np.asarray(predicted, dtype=np.float64)
    g = np.asarray(realized, dtype=np.float64)
    if q.shape != g.shape or q.ndim != 1 or not len(q) or not (np.isfinite(q).all() and np.isfinite(g).all()):
        raise ValueError("Finite aligned Q and return-to-go vectors required")
    error = q - g
    correlation = float(np.corrcoef(q, g)[0, 1]) if len(q) > 1 and q.std() and g.std() else None
    return dict(bias=float(error.mean()), mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt(np.mean(error ** 2))), correlation=correlation,
                observations=len(q))


def paired_cluster_interval(sam, adam, *, bootstrap=5000, seed=17):
    """Resample adaptation seeds, then paired evaluation seeds within each seed."""
    first, second = np.asarray(sam, dtype=np.float64), np.asarray(adam, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 2 or min(first.shape) < 2:
        raise ValueError("Expected matched adaptation × evaluation seed matrices")
    if not (np.isfinite(first).all() and np.isfinite(second).all()) or bootstrap < 100:
        raise ValueError("Finite paired data and at least 100 bootstrap draws required")
    delta = first - second
    rng = np.random.default_rng(seed)
    cluster = rng.integers(0, len(delta), (bootstrap, len(delta)))
    episode = rng.integers(0, delta.shape[1], (bootstrap, *delta.shape))
    sample = delta[cluster[:, :, None], episode].mean(axis=(1, 2))
    low, high = np.quantile(sample, [.025, .975])
    return dict(mean_difference=float(delta.mean()), ci95_low=float(low), ci95_high=float(high),
                adaptation_seed_differences=delta.mean(axis=1).tolist(),
                adaptation_seeds=len(delta), evaluation_seeds=delta.shape[1],
                bootstrap_replicates=bootstrap)

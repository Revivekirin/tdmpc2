"""Reference-return arithmetic; rollout collection requires validated snapshots."""
from __future__ import annotations

import math


def finite_return(rewards, discount, *, terminated=None, bootstrap=None):
    rewards = [float(r) for r in rewards]
    if not rewards or not 0 < discount <= 1 or not math.isfinite(discount):
        raise ValueError("Invalid horizon or discount")
    if terminated is None:
        terminated = [False] * len(rewards)
    if len(terminated) != len(rewards) or not all(map(math.isfinite, rewards)):
        raise ValueError("Invalid reward or termination sequence")
    total = 0.0
    for i, (reward, done) in enumerate(zip(rewards, terminated)):
        total += discount**i * reward
        if done:
            return total
    if bootstrap is not None:
        if not math.isfinite(bootstrap):
            raise ValueError("Invalid bootstrap")
        total += discount**len(rewards) * bootstrap
    return total


def mc_summary(returns):
    import statistics
    values = [float(x) for x in returns]
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("Invalid MC returns")
    return {"mc_samples": len(values), "q_reference": statistics.mean(values),
            "mc_standard_error": statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else None}

"""Dependency-free paired value diagnostics; no pseudo-replication claims."""
from __future__ import annotations

import math
import statistics as st


def _paired(predicted, reference):
    p, r = list(map(float, predicted)), list(map(float, reference))
    if not p or len(p) != len(r) or not all(map(math.isfinite, p + r)):
        raise ValueError("Expected equal nonempty finite paired arrays")
    return p, r


def _corr(a, b):
    if len(a) < 3:
        return None
    ma, mb = st.mean(a), st.mean(b)
    aa, bb = [x - ma for x in a], [x - mb for x in b]
    den = math.sqrt(sum(x*x for x in aa) * sum(x*x for x in bb))
    return sum(x*y for x, y in zip(aa, bb)) / den if den else None


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in range(i, j):
            ranks[order[k]] = (i + j - 1) / 2
        i = j
    return ranks


def calibration(predicted, reference):
    p, r = _paired(predicted, reference)
    e = [x-y for x, y in zip(p, r)]
    bias = st.mean(e)
    var = st.pvariance(e)
    rr = st.pvariance(r)
    pearson = _corr(p, r)
    return {
        "n": len(e), "mae": st.mean(map(abs, e)),
        "rmse": math.sqrt(st.mean(x*x for x in e)),
        "signed_bias": bias, "median_absolute_error": st.median(map(abs, e)),
        "relative_error": st.mean(map(abs, e)) / st.mean(map(abs, r)) if any(r) else None,
        "pearson": pearson, "spearman": _corr(_ranks(p), _ranks(r)),
        "calibration_slope": _corr(p, r) * math.sqrt(st.pvariance(p) / rr) if pearson is not None and rr else None,
        "calibration_intercept": st.mean(p) - (pearson * math.sqrt(st.pvariance(p) / rr)) * st.mean(r) if pearson is not None and rr else None,
        "prediction_mean": st.mean(p), "prediction_variance": st.pvariance(p),
        "reference_mean": st.mean(r), "reference_variance": rr,
        "centered_mae": st.mean(abs(x-bias) for x in e),
        "error_variance": var, "bias_mse_fraction": bias*bias / (bias*bias+var) if bias*bias+var else None,
        "prediction_reference_variance_ratio": st.pvariance(p)/rr if rr else None,
    }


def shift_recovery(nominal_error, shifted_error, adapted_error, *, epsilon=1e-9):
    values = [float(x) for x in (nominal_error, shifted_error, adapted_error)]
    if not all(map(math.isfinite, values)) or any(x < 0 for x in values):
        raise ValueError("Expected finite nonnegative errors")
    delta = values[1] - values[0]
    return {"delta_shift": delta, "delta_adapt": values[1]-values[2],
            "recovery_fraction": (values[1]-values[2])/delta if delta > epsilon else None}


def candidate_ranking(predicted, reference, candidate_ids):
    p, r = _paired(predicted, reference)
    ids = list(candidate_ids)
    if len(ids) != len(p):
        raise ValueError("Candidate identifiers must be paired")
    groups = {}
    for i, key in enumerate(ids):
        groups.setdefault(key, []).append(i)
    centered_p, centered_r = [], []
    for indices in groups.values():
        pm, rm = st.mean(p[i] for i in indices), st.mean(r[i] for i in indices)
        centered_p.extend(p[i]-pm for i in indices)
        centered_r.extend(r[i]-rm for i in indices)
    return {"candidate_centered_mae": st.mean(abs(x-y) for x,y in zip(centered_p, centered_r)),
            "candidate_centered_spearman": _corr(_ranks(centered_p), _ranks(centered_r))}

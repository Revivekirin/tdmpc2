"""Candidate-set ranking diagnostics for matched model and realized scores."""

from __future__ import annotations

import math
import numpy as np


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    for value in np.unique(values):
        indices = np.flatnonzero(values[order] == value)
        ranks[order[indices]] = float(indices.mean() + 1)
    return ranks


def candidate_ranking_metrics(model_scores, realized_scores, top_k: int = 1) -> dict:
    model = np.asarray(model_scores, dtype=float)
    real = np.asarray(realized_scores, dtype=float)
    if model.shape != real.shape or model.ndim != 1 or model.size < 2:
        raise ValueError("Expected at least two paired candidate scores")
    if not np.isfinite(model).all() or not np.isfinite(real).all():
        raise ValueError("Nonfinite candidate score")
    if type(top_k) is not int or not 1 <= top_k <= len(model):
        raise ValueError("Invalid top_k")
    model_rank = _average_ranks(model)
    real_rank = _average_ranks(real)
    if np.std(model_rank) == 0 or np.std(real_rank) == 0:
        spearman = None
    else:
        spearman = float(np.corrcoef(model_rank, real_rank)[0, 1])
    concordant = discordant = model_ties = real_ties = 0
    for i in range(len(model)):
        for j in range(i + 1, len(model)):
            a = np.sign(model[i] - model[j])
            b = np.sign(real[i] - real[j])
            if a == 0 and b != 0:
                model_ties += 1
            elif b == 0 and a != 0:
                real_ties += 1
            elif a * b > 0:
                concordant += 1
            elif a * b < 0:
                discordant += 1
    denominator = math.sqrt((concordant + discordant + model_ties) *
                            (concordant + discordant + real_ties))
    kendall = (concordant - discordant) / denominator if denominator else None
    model_top = set(np.argsort(model, kind="stable")[-top_k:])
    real_top = set(np.argsort(real, kind="stable")[-top_k:])
    chosen = int(np.argmax(model))
    return dict(candidate_count=len(model), spearman=spearman, kendall_tau_b=kendall,
                top_k_overlap=len(model_top & real_top) / top_k,
                best_candidate_agreement=chosen == int(np.argmax(real)),
                candidate_set_regret=float(real.max() - real[chosen]),
                model_score_margin=float(np.sort(model)[-1] - np.sort(model)[-2]))

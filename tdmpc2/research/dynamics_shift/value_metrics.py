"""Q calibration under an explicitly matched continuation policy."""

from __future__ import annotations

import numpy as np


def q_calibration(predicted_values, realized_returns, *,
                  matched_continuation_policy: bool) -> dict:
    prediction = np.asarray(predicted_values, dtype=float)
    realized = np.asarray(realized_returns, dtype=float)
    if prediction.shape != realized.shape or prediction.ndim != 1 or prediction.size == 0:
        raise ValueError("Expected paired one-dimensional Q and return arrays")
    if not np.isfinite(prediction).all() or not np.isfinite(realized).all():
        raise ValueError("Nonfinite Q or return")
    difference = prediction - realized
    label = ("matched_policy_q_error" if matched_continuation_policy
             else "mpc_return_discrepancy")
    return dict(metric_family=label, sample_count=prediction.size,
                mae=float(np.abs(difference).mean()),
                rmse=float(np.sqrt(np.square(difference).mean())),
                signed_bias=float(difference.mean()))

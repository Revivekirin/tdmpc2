"""Empirical prediction bounds and numerical exact-triangle validation."""

from __future__ import annotations

import math


def bound_values(*, base_loss, physical_loss, virtual_loss, kappa, physical_norm,
                 radius, s0_estimate, s1_estimate, tolerance=1e-8):
    values = (base_loss, physical_loss, virtual_loss, kappa, physical_norm,
              radius, s0_estimate, s1_estimate)
    if any(not math.isfinite(x) for x in values) or any(x < -tolerance for x in values):
        raise ValueError("Bound inputs must be finite and nonnegative")
    exact = (math.sqrt(max(0.0, virtual_loss)) + kappa) ** 2
    direct = (math.sqrt(max(0.0, base_loss)) + physical_norm) ** 2
    s0 = (math.sqrt(max(0.0, base_loss + s0_estimate)) + kappa) ** 2
    s1 = (math.sqrt(max(0.0, base_loss + radius * math.sqrt(s1_estimate))) + kappa) ** 2
    if physical_loss > exact + tolerance * max(1.0, physical_loss, exact):
        raise AssertionError("Exact triangle bound violated")
    if physical_loss > direct + tolerance * max(1.0, physical_loss, direct):
        raise AssertionError("Direct physical triangle bound violated")
    if physical_loss > s0 + tolerance * max(1.0, physical_loss, s0):
        raise AssertionError("S0 candidate search must include the optimized u")
    return dict(actual_physical_mse=physical_loss, exact_triangle_bound=exact,
                direct_physical_bound=direct, s0_empirical_estimate=s0,
                s1_empirical_estimate=s1, exact_violation=False,
                direct_violation=physical_loss > direct + tolerance * max(1.0, direct),
                s0_estimate_violation=physical_loss > s0 + tolerance * max(1.0, s0),
                s1_estimate_violation=physical_loss > s1 + tolerance * max(1.0, s1),
                exact_tightness=physical_loss / exact if exact > 1e-18 else None,
                direct_tightness=physical_loss / direct if direct > 1e-18 else None,
                s0_tightness=physical_loss / s0 if s0 > 1e-18 else None,
                s1_tightness=physical_loss / s1 if s1 > 1e-18 else None,
                kappa_contribution=kappa,
                s0_sharpness_contribution=s0_estimate,
                s1_sharpness_contribution=radius * math.sqrt(s1_estimate))

"""Compact two-family SVG summaries; no dense scatter or cross markers."""

from __future__ import annotations

import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("family", "row", "column", "value", "sample_count"))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(records):
    groups = defaultdict(list)
    for family, row, column, value in records:
        if value not in (None, ""):
            groups[(family, row, column)].append(float(value))
    return [dict(family=f, row=r, column=c, value=mean(values), sample_count=len(values))
            for (f, r, c), values in sorted(groups.items())]


def _figure(path, title, subtitle, records):
    rows = _summarize(records)
    _write(path.with_name(path.stem + "-source.csv"), rows)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1808" height="1017" viewBox="0 0 1808 1017">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="60" y="54" font-size="27" font-family="sans-serif" font-weight="700">{escape(title)}</text>',
             f'<text x="60" y="83" font-size="15" font-family="sans-serif" fill="#555">{escape(subtitle)}</text>']
    for panel, family in enumerate(("torso_mass", "bthigh_damping")):
        subset = [r for r in rows if r["family"] == family]
        left = 60 + panel * 890
        top = 180
        columns = sorted({r["column"] for r in subset})
        labels = sorted({r["row"] for r in subset})
        if not columns or not labels:
            continue
        cell_width = min(125, 620 / len(columns))
        cell_height = min(55, 670 / len(labels))
        x0 = left + 230
        lookup = {(r["row"], r["column"]): r for r in subset}
        scales = {}
        for column in columns:
            values = [float(r["value"]) for r in subset if r["column"] == column]
            scales[column] = (min(values), max(values))
        parts.append(f'<text x="{left}" y="137" font-size="22" font-family="sans-serif" font-weight="600">{escape(family)}</text>')
        for ci, column in enumerate(columns):
            x = x0 + ci * cell_width
            parts.append(f'<text x="{x+cell_width/2:.1f}" y="169" text-anchor="middle" font-size="13" font-family="sans-serif">{escape(column)}</text>')
        for ri, label in enumerate(labels):
            y = top + ri * cell_height
            parts.append(f'<text x="{x0-10}" y="{y+cell_height*.65:.1f}" text-anchor="end" font-size="13" font-family="sans-serif">{escape(label)}</text>')
            for ci, column in enumerate(columns):
                item = lookup.get((label, column))
                x = x0 + ci * cell_width
                if item is None:
                    parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_width-3:.1f}" height="{cell_height-3:.1f}" fill="#eee"/>')
                    continue
                low, high = scales[column]
                alpha = (float(item["value"]) - low) / (high - low or 1)
                color = f'rgb({int(233-135*alpha)},{int(241-92*alpha)},{int(249-50*alpha)})'
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_width-3:.1f}" height="{cell_height-3:.1f}" fill="{color}"/>')
                value = float(item["value"])
                parts.append(f'<text x="{x+cell_width/2:.1f}" y="{y+cell_height*.62:.1f}" text-anchor="middle" font-size="13" font-family="sans-serif">{value:.3g}</text>')
        parts.append(f'<text x="{left}" y="952" font-size="13" font-family="sans-serif" fill="#555">Cell values are measured means; n and raw identity are in the source CSV.</text>')
    path.write_text("\n".join(parts + ["</svg>"]) + "\n")


def render_all(output):
    output = Path(output)
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    physical = _read(output / "physical_transition_metrics.csv")
    response = _read(output / "parameter_response_metrics.csv")
    equivalence = _read(output / "equivalence_metrics.csv")
    bounds = _read(output / "bound_metrics.csv")
    paired = _read(output / "paired_contrasts.csv")
    if not all((physical, response, equivalence, bounds, paired)):
        return 0
    maximum_radius = max(float(r["radius"]) for r in bounds)
    magnitudes = sorted({abs(float(r["eta"])) for r in bounds})
    selected_eta = min(magnitudes, key=lambda x: abs(x - 0.05))
    label = lambda r: f"k{float(r['ratio']):g} {r['method']}"
    _figure(figures / "F1_physical_latent.svg", "F1 · Physical magnitude and latent transition change",
            "Held-out paired one-step transitions; rows = base physical ratios; columns = |log-ratio perturbation|",
            ((r["parameter"], f"k{float(r['ratio']):g}", f"{abs(float(r['eta'])):g}", r["encoded_next_state_rms"])
             for r in physical if r["split"] == "heldout" and float(r["eta"]) != 0))
    _figure(figures / "F2_radius_coverage.svg", "F2 · Radius and held-out coverage",
            "Nonlinear virtual perturbation; mean across measured ±η; negative coverage is retained",
            ((r["parameter"], label(r), f"ρ={float(r['radius']):g}", r["heldout_coverage"])
             for r in equivalence if r["direction"] == "nonlinear"))
    _figure(figures / "F3_required_norm.svg", "F3 · Physical perturbation and optimized parameter norm",
            f"Actual optimized ||u||, capped at ρ={maximum_radius:g}; not the minimum required norm; mean across ±η",
            ((r["parameter"], label(r), f"|η|={abs(float(r['eta'])):g}", r["parameter_norm"])
             for r in equivalence if r["direction"] == "nonlinear" and float(r["radius"]) == maximum_radius))
    _figure(figures / "F4_linear_nonlinear.svg", "F4 · Linearized and nonlinear held-out residual",
            f"Same fitted u evaluated on held-out source; ρ={maximum_radius:g}; mean across measured ±η",
            ((r["parameter"], label(r), r["direction"], r["heldout_residual"])
             for r in equivalence if r["direction"] in ("linearized", "nonlinear") and float(r["radius"]) == maximum_radius))
    _figure(figures / "F5_adam_sam.svg", "F5 · Matched Adam and SAM κ and coverage",
            f"Same condition and adaptation seed; |η|={selected_eta:g}, ρ={maximum_radius:g}; values are absolute",
            ((r["parameter"], f"k{float(r['ratio']):g}", col, r[key]) for r in paired
             if abs(float(r["eta"])) == selected_eta and float(r["radius"]) == maximum_radius
             for col,key in (("Adam κ", "adam_kappa"), ("SAM κ", "sam_kappa"),
                             ("Adam cov.", "adam_coverage"), ("SAM cov.", "sam_coverage"))))
    _figure(figures / "F6_sharpness_kappa.svg", "F6 · Sharpness and equivalence residual",
            f"S1 finite-search estimate and nonlinear held-out κ; η=+{selected_eta:g}, ρ={maximum_radius:g}",
            ((r["parameter"], label(r), col, value) for r in bounds
             if float(r["eta"]) == selected_eta and float(r["radius"]) == maximum_radius
             for col,value in (("S1", r["s1_estimate"]),
                               ("κ", next((x["heldout_residual"] for x in equivalence
                                            if x["direction"] == "nonlinear" and all(x[k] == r[k] for k in
                                            ("parameter", "ratio", "method", "adaptation_seed", "eta", "radius"))), None)))))
    _figure(figures / "F7_bounds.svg", "F7 · Actual physical MSE and bound values",
            f"Held-out bank; η=+{selected_eta:g}, ρ={maximum_radius:g}; S0/S1 are empirical estimates",
            ((r["parameter"], label(r), col, r[key]) for r in bounds
             if float(r["eta"]) == selected_eta and float(r["radius"]) == maximum_radius
             for col,key in (("Actual", "actual_physical_mse"), ("Exact", "exact_triangle_bound"),
                             ("Direct", "direct_physical_bound"), ("S0 est.", "s0_empirical_estimate"),
                             ("S1 est.", "s1_empirical_estimate"))))
    _figure(figures / "F8_tightness.svg", "F8 · Bound tightness by radius and perturbation",
            "Mean S1-estimate tightness across physical ratios, checkpoint methods and adaptation seeds",
            ((r["parameter"], f"|η|={abs(float(r['eta'])):g}", f"ρ={float(r['radius']):g}", r["s1_tightness"])
             for r in bounds))
    _figure(figures / "F9_condition_comparison.svg", "F9 · Frozen, Adam and SAM by physical condition",
            f"Nonlinear held-out coverage; η=+{selected_eta:g}, ρ={maximum_radius:g}; D1 final checkpoints",
            ((r["parameter"], f"k{float(r['ratio']):g}", r["method"], r["heldout_coverage"])
             for r in equivalence if r["direction"] == "nonlinear" and float(r["eta"]) == selected_eta
             and float(r["radius"]) == maximum_radius))
    return len(list(figures.glob("F*.svg")))

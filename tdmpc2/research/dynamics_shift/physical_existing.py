"""Reconcile previously measured physical, frozen-control and latent summaries."""

from __future__ import annotations

import csv
import hashlib
from html import escape
import json
from pathlib import Path
from typing import Any

SOURCES = {
    "physical": "physical-summary/physical_response_by_severity.csv",
    "frozen": "frozen-summary/frozen_generalization.csv",
    "latent": "heldout-latent-summary/latent_error_by_severity.csv",
}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def existing_profile(reference_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = reference_root.resolve(strict=True)
    data = {name: _read(root / relative) for name, relative in SOURCES.items()}
    def key(row):
        return row["parameter"], float(row["severity"]), row["schedule"]
    def index(rows, *, horizon=None):
        result = {}
        for row in rows:
            if horizon is not None and int(row["horizon"]) != horizon:
                continue
            identity = key(row)
            if identity in result:
                raise ValueError(f"Duplicate historical physical condition: {identity}")
            result[identity] = row
        return result
    physical = index(data["physical"])
    frozen = index(data["frozen"])
    latent_h1 = index(data["latent"], horizon=1)
    latent_h3 = index(data["latent"], horizon=3)
    common = sorted(physical.keys() & frozen.keys() & latent_h1.keys() & latent_h3.keys())
    if not common:
        raise ValueError("No common historical physical conditions")
    rows = []
    for parameter, severity, schedule in common:
        identity = (parameter, severity, schedule)
        p, f, h1, h3 = (table[identity] for table in (physical, frozen, latent_h1, latent_h3))
        rows.append(dict(parameter=parameter, severity=severity, schedule=schedule,
                         physical_observations=int(p["observations"]),
                         physical_seeds=int(p["seeds"]),
                         mixed_state_l2_mean=float(p["mixed_state_l2_mean"]),
                         root_acceleration_difference_mean=float(p["root_acceleration_difference_mean"]),
                         frozen_episode_return_mean=float(f["episode_return_mean"]),
                         frozen_evaluation_seeds=int(f["seeds"]),
                         frozen_return_ci95_low=float(f["return_ci95_low"]),
                         frozen_return_ci95_high=float(f["return_ci95_high"]),
                         latent_h1_mse_mean=float(h1["latent_mse_mean"]),
                         latent_h3_mse_mean=float(h3["latent_mse_mean"]),
                         latent_evaluation_seeds=int(h1["seeds"])))
    provenance = dict(results_root=str(root), sources={name: dict(
        path=str((root / relative).resolve()),
        sha256=hashlib.sha256((root / relative).read_bytes()).hexdigest(),
        rows=len(data[name])) for name, relative in SOURCES.items()},
        common_conditions=len(common),
        interpretation="Historical aggregate tables from separate physical probes, frozen control and latent evaluation. Do not treat rows as paired trajectories or matched evaluation seeds.")
    return rows, provenance


def _plot(rows: list[dict[str, Any]], path: Path, field: str, label: str) -> None:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["parameter"], []).append(row)
    xs = [float(row["severity"]) for row in rows]
    ys = [float(row[field]) for row in rows]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x0 == x1:
        x0 -= 1
        x1 += 1
    if y0 == y1:
        y0 -= 1
        y1 += 1
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="480">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="60" y="28" font-size="17">{escape(label)}</text>',
             '<text x="330" y="460" font-size="13">Physical parameter ratio</text>',
             '<line x1="70" y1="420" x2="750" y2="420" stroke="black"/>',
             '<line x1="70" y1="60" x2="70" y2="420" stroke="black"/>']
    for index, (name, group) in enumerate(sorted(groups.items())):
        color = ("#176b88", "#c14f31", "#63853b")[index % 3]
        points = [(70 + 680 * (float(row["severity"]) - x0) / (x1 - x0),
                   420 - 360 * (float(row[field]) - y0) / (y1 - y0))
                  for row in sorted(group, key=lambda row: row["severity"])]
        lines.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" '
                     f'fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in points:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        lines.append(f'<text x="560" y="{45 + 18 * index}" fill="{color}" font-size="12">'
                     f'{escape(name)}</text>')
    lines.append(f'<text x="70" y="438" font-size="11">{x0:g}</text>')
    lines.append(f'<text x="720" y="438" font-size="11">{x1:g}</text>')
    lines.append(f'<text x="10" y="420" font-size="11">{y0:.3g}</text>')
    lines.append(f'<text x="10" y="70" font-size="11">{y1:.3g}</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines) + "\n")


def write_profile(rows: list[dict[str, Any]], provenance: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    with (output / "physical_profile.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for field, label in (
        ("mixed_state_l2_mean", "Recorded physical response: mixed state L2"),
        ("frozen_episode_return_mean", "Frozen episode return"),
        ("latent_h1_mse_mean", "Frozen latent prediction H1 MSE"),
        ("latent_h3_mse_mean", "Frozen latent prediction H3 MSE"),
    ):
        _plot(rows, output / (field + ".svg"), field, label)

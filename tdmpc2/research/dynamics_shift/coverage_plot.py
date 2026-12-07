"""SVG coverage figure from saved inventory; no simulator or model import."""

from __future__ import annotations

import csv
from collections import Counter
from html import escape
import hashlib
from pathlib import Path
from typing import Any


def render_coverage(rows: list[dict[str, Any]], output: Path) -> None:
    """Render observed method × budget counts; absent cells stay blank."""
    counts = Counter((str(row.get("method") or "UNKNOWN"),
                      str(row.get("environment_steps") or "UNKNOWN"))
                     for row in rows)
    methods = sorted({method for method, _ in counts})
    budgets = sorted({budget for _, budget in counts},
                     key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value))
    output.mkdir(parents=True, exist_ok=False)
    with (output / "coverage_source.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "environment_steps", "checkpoints"))
        for method in methods:
            for budget in budgets:
                writer.writerow((method, budget, counts[method, budget]))
    width = max(480, 250 + 92 * len(budgets))
    height = max(180, 105 + 42 * len(methods))
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="20" y="28" font-size="18" font-family="sans-serif">Checkpoint coverage</text>']
    if not methods or not budgets:
        lines.append('<text x="20" y="70" font-size="13" font-family="sans-serif">No checkpoints</text>')
    for col, budget in enumerate(budgets):
        x = 240 + col * 92
        lines.append(f'<text x="{x}" y="72" font-size="12" font-family="sans-serif">{escape(budget)}</text>')
    for index, method in enumerate(methods):
        y = 92 + index * 42
        lines.append(f'<text x="20" y="{y + 22}" font-size="12" font-family="sans-serif">'
                     f'{escape(method)}</text>')
        for col, budget in enumerate(budgets):
            count = counts[method, budget]
            x = 230 + col * 92
            color = "#2b7a78" if count else "#eeeeee"
            lines.append(f'<rect x="{x}" y="{y}" width="76" height="31" fill="{color}"/>')
            if count:
                lines.append(f'<text x="{x + 38}" y="{y + 21}" text-anchor="middle" fill="white" '
                             f'font-size="12" font-family="sans-serif">{count}</text>')
    lines.append("</svg>")
    (output / "checkpoint_coverage.svg").write_text("\n".join(lines) + "\n")


def render_control_summary(rows: list[dict[str, Any]], output: Path, *,
                           title: str = "Measured control return",
                           y_label: str = "Mean episode return",
                           stem_prefix: str = "control-", y_min_zero: bool = False,
                           x_field: str = "environment_steps",
                           x_label: str = "Environment steps") -> list[Path]:
    """Draw only measured checkpoint points, separated by evaluation condition."""
    by_environment: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_environment.setdefault(str(row["evaluation_environment"]), []).append(row)
    files = []
    colors = ("#176b88", "#c14f31", "#6b569b", "#438149", "#b08725")
    for environment, group in sorted(by_environment.items()):
        points = [(row, int(row[x_field]), float(row["mean_return"]))
                  for row in group]
        x_values = [step for _, step, _ in points]
        y_values = [value for _, _, value in points]
        left, right = min(x_values), max(x_values)
        bottom, top = min(y_values), max(y_values)
        if left == right:
            left -= 1
            right += 1
        if bottom == top:
            bottom -= 1
            top += 1
        if y_min_zero:
            bottom = max(0.0, bottom)
            if top <= bottom:
                top = bottom + max(abs(bottom) * 0.1, 1e-6)
        methods = sorted({str(row["method"]) for row, _, _ in points})
        palette = {method: colors[int(hashlib.sha256(method.encode()).hexdigest(), 16) % len(colors)]
                   for method in methods}
        lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="480" viewBox="0 0 760 480">',
                 '<rect width="100%" height="100%" fill="white"/>',
                 f'<text x="60" y="28" font-size="16" font-family="sans-serif">{escape(title)}</text>',
                 f'<text x="60" y="48" font-size="11" font-family="sans-serif">{escape(environment)}</text>',
                 '<line x1="70" y1="410" x2="710" y2="410" stroke="black"/>',
                 '<line x1="70" y1="80" x2="70" y2="410" stroke="black"/>',
                 f'<text x="340" y="452" font-size="12" font-family="sans-serif">{escape(x_label)}</text>',
                 f'<text x="75" y="72" font-size="12" font-family="sans-serif">{escape(y_label)}</text>',
                 f'<text x="70" y="428" font-size="10">{left}</text>',
                 f'<text x="670" y="428" font-size="10">{right}</text>',
                 f'<text x="12" y="410" font-size="10">{bottom:.3g}</text>',
                 f'<text x="12" y="85" font-size="10">{top:.3g}</text>']
        by_method: dict[str, list[tuple[int, float]]] = {}
        for row, step, value in points:
            by_method.setdefault(str(row["method"]), []).append((step, value))
        for method, series in by_method.items():
            if len(series) < 2:
                continue
            vertices = [(70 + 640 * (step - left) / (right - left),
                         410 - 330 * (value - bottom) / (top - bottom))
                        for step, value in sorted(series)]
            lines.append(f'<polyline points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in vertices)}" '
                         f'fill="none" stroke="{palette[method]}" stroke-width="2"/>')
        for row, step, value in points:
            x = 70 + 640 * (step - left) / (right - left)
            y = 410 - 330 * (value - bottom) / (top - bottom)
            lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" '
                         f'fill="{palette[str(row["method"])]}"/>')
        for index, method in enumerate(methods):
            lines.append(f'<text x="{540}" y="{85 + index * 18}" font-size="11" '
                         f'fill="{palette[method]}" font-family="sans-serif">'
                         f'{escape(method)}</text>')
        lines.append("</svg>")
        stem = stem_prefix + hashlib.sha256(environment.encode()).hexdigest()[:10]
        path = output / (stem + ".svg")
        path.write_text("\n".join(lines) + "\n")
        with (output / (stem + "-source.csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(group[0]))
            writer.writeheader()
            writer.writerows(group)
        files.append(path)
    return files

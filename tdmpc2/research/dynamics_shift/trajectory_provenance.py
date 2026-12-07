"""Read measured optimizer counters for existing checkpoint snapshots."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path


def optimizer_step_rows(catalog_rows: list[dict]) -> list[dict]:
    cache: dict[Path, tuple[str, dict[int, dict]]] = {}
    result = []
    for checkpoint in catalog_rows:
        path = Path(checkpoint["local_source_path"])
        directory = path.parent
        budget = int(checkpoint["environment_steps"])
        if directory not in cache:
            csv_path = directory / "online_steps.csv"
            jsonl_path = directory / "training.jsonl"
            if csv_path.is_file():
                with csv_path.open(newline="") as stream:
                    entries = {int(item["adaptation_steps"]): item
                               for item in csv.DictReader(stream)}
                cache[directory] = (str(csv_path), entries)
            elif jsonl_path.is_file():
                entries = {}
                with jsonl_path.open() as stream:
                    for line in stream:
                        item = json.loads(line)
                        step = item.get("global_step", item.get("transition"))
                        if step is not None:
                            entries[int(step)] = item
                cache[directory] = (str(jsonl_path), entries)
            else:
                cache[directory] = ("", {})
        source, entries = cache[directory]
        entry = entries.get(budget)
        counters = {"dynamics_optimizer_steps": None, "q_optimizer_steps": None,
                    "joint_optimizer_steps": None}
        status = "NOT_RECORDED"
        if entry is not None:
            if "gradient_updates" in entry:
                counters["dynamics_optimizer_steps"] = int(entry["gradient_updates"])
                status = "RECORDED"
            elif "dynamics_steps" in entry and "q_steps" in entry:
                counters["dynamics_optimizer_steps"] = int(entry["dynamics_steps"])
                counters["q_optimizer_steps"] = int(entry["q_steps"])
                status = "RECORDED"
            elif "updates" in entry:
                counters["joint_optimizer_steps"] = int(entry["updates"])
                status = "RECORDED"
        elif budget == 0 and checkpoint.get("catalog_load_status") == "PASS":
            # A zero-step snapshot was checked for equality with the nominal model.
            if checkpoint["label"].startswith("DQ"):
                counters["dynamics_optimizer_steps"] = 0
                counters["q_optimizer_steps"] = 0
            elif checkpoint["label"] == "Full Joint RL":
                counters["joint_optimizer_steps"] = 0
            else:
                counters["dynamics_optimizer_steps"] = 0
            status = "ZERO_STEP_VALIDATED"
        if checkpoint["label"] == "Nominal 750k reference":
            status = "NOMINAL_PRETRAINING_NOT_ADAPTATION"
        result.append(dict(checkpoint_id=checkpoint["checkpoint_id"],
                           label=checkpoint["label"],
                           environment_steps=budget, **counters,
                           counter_status=status, log_path=source))
    return result


def render_optimizer_steps(rows: list[dict], output: Path) -> None:
    """Plot recorded counters only; each module keeps its own counter."""
    series = defaultdict(list)
    for row in rows:
        if row["counter_status"] not in ("RECORDED", "ZERO_STEP_VALIDATED"):
            continue
        for field, label in (("dynamics_optimizer_steps", "D"),
                             ("q_optimizer_steps", "Q"),
                             ("joint_optimizer_steps", "joint")):
            if row[field] is not None:
                series[(row["label"], label)].append((int(row["environment_steps"]),
                                                        int(row[field])))
    labels = sorted(series)
    max_x = max((x for points in series.values() for x, _ in points), default=1)
    max_y = max((y for points in series.values() for _, y in points), default=1)
    width, height = 980, max(410, 150 + 19 * len(labels))
    plot_right, plot_bottom = 650, height - 55
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="55" y="28" font-size="17">Recorded adaptation optimizer steps</text>',
             f'<line x1="70" y1="50" x2="70" y2="{plot_bottom}" stroke="#333"/>',
             f'<line x1="70" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" stroke="#333"/>',
             f'<text x="230" y="{height-15}" font-size="12">Environment interactions</text>',
             '<text x="12" y="44" font-size="12">Optimizer steps</text>']
    for index in range(5):
        step = round(max_x * index / 4)
        x = 70 + (plot_right - 70) * index / 4
        lines.append(f'<text x="{x:.1f}" y="{plot_bottom+16}" font-size="10" text-anchor="middle">{step}</text>')
        count = round(max_y * index / 4)
        y = plot_bottom - (plot_bottom - 50) * index / 4
        lines.append(f'<text x="60" y="{y+4:.1f}" font-size="10" text-anchor="end">{count}</text>')
    colors = ("#176b88", "#c14f31", "#6b569b", "#438149", "#b08725", "#865f41")
    for index, label in enumerate(labels):
        points = sorted(series[label])
        color = colors[index % len(colors)]
        coords = [(70 + (plot_right - 70) * x / max_x,
                   plot_bottom - (plot_bottom - 50) * y / max_y) for x, y in points]
        if len(coords) > 1:
            lines.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in coords)}" '
                         f'fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in coords:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
        lines.append(f'<text x="680" y="{70+19*index}" font-size="11" fill="{color}">'
                     f'{escape(label[0])} ({label[1]})</text>')
    lines.append('</svg>')
    output.write_text("\n".join(lines) + "\n")


def training_loss_rows(catalog_rows: list[dict]) -> list[dict]:
    """Extract recorded dynamics losses at update events for Adam/SAM pairs."""
    selected = {}
    for item in catalog_rows:
        if item["label"] in ("D1 Adam fixed", "D1 SAM fixed",
                             "DQ1 Adam fixed", "DQ1 SAM fixed"):
            selected[item["label"]] = Path(item["local_source_path"]).parent
    records = []
    for label, directory in selected.items():
        csv_path = directory / "online_steps.csv"
        jsonl_path = directory / "training.jsonl"
        if csv_path.is_file():
            with csv_path.open(newline="") as stream:
                for item in csv.DictReader(stream):
                    if item.get("training_loss"):
                        records.append(dict(label=label,
                                            environment_steps=int(item["adaptation_steps"]),
                                            dynamics_optimizer_steps=int(item["gradient_updates"]),
                                            dynamics_training_loss=float(item["training_loss"]),
                                            source_log=str(csv_path)))
        elif jsonl_path.is_file():
            with jsonl_path.open() as stream:
                for line in stream:
                    item = json.loads(line)
                    loss = item.get("metrics", {}).get("dynamics_loss")
                    if loss is not None:
                        records.append(dict(label=label,
                                            environment_steps=int(item["global_step"]),
                                            dynamics_optimizer_steps=int(item["dynamics_steps"]),
                                            dynamics_training_loss=float(loss),
                                            source_log=str(jsonl_path)))
    return sorted(records, key=lambda item: (item["label"], item["environment_steps"]))


def render_training_loss(rows: list[dict], output: Path, family: str) -> None:
    """Render measured per-update training loss within one objective family."""
    import math
    labels = (f"{family} Adam fixed", f"{family} SAM fixed")
    group = [row for row in rows if row["label"] in labels and
             row["dynamics_training_loss"] > 0]
    if not group:
        return
    ymin = min(math.log10(row["dynamics_training_loss"]) for row in group)
    ymax = max(math.log10(row["dynamics_training_loss"]) for row in group)
    if ymin == ymax:
        ymax += 1
    xmax = max(row["dynamics_optimizer_steps"] for row in group)
    colors = {labels[0]: "#176b88", labels[1]: "#c14f31"}
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="460">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="65" y="30" font-size="17">{escape(family)} Adam/SAM recorded dynamics training loss</text>',
             '<text x="250" y="445" font-size="12">Dynamics optimizer steps</text>',
             '<text x="10" y="55" font-size="12">log10(loss)</text>',
             '<line x1="70" y1="60" x2="70" y2="405" stroke="#333"/>',
             '<line x1="70" y1="405" x2="690" y2="405" stroke="#333"/>']
    for index in range(5):
        x = 70 + 620 * index / 4
        y = 405 - 345 * index / 4
        lines.extend((f'<text x="{x:.1f}" y="422" text-anchor="middle" font-size="10">'
                      f'{round(xmax * index / 4)}</text>',
                      f'<text x="62" y="{y+4:.1f}" text-anchor="end" font-size="10">'
                      f'{(ymin + (ymax-ymin)*index/4):.2f}</text>'))
    for index, label in enumerate(labels):
        points = [(70 + 620 * row["dynamics_optimizer_steps"] / xmax,
                   405 - 345 * (math.log10(row["dynamics_training_loss"]) - ymin) / (ymax-ymin))
                  for row in group if row["label"] == label]
        if points:
            lines.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in points)}" '
                         f'fill="none" stroke="{colors[label]}" stroke-width="1.5"/>')
        lines.append(f'<text x="540" y="{70+18*index}" fill="{colors[label]}" font-size="11">'
                     f'{escape(label)}</text>')
    lines.append('</svg>')
    output.write_text("\n".join(lines) + "\n")

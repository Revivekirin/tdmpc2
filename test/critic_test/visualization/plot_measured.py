"""Plot only measured, saved E01–E03 summaries."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def run(output_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(output_root)
    source = root/"metrics/output_distribution.csv"
    if not source.is_file():
        return []
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained")
    colors = {"frozen": "#777777", "td": "#347bbd", "mc": "#e58b2a",
              "td_n": "#3e9459"}
    methods = sorted({r["method"] for r in rows})
    for method in methods:
        group = [r for r in rows if r["method"] == method]
        axes[0].scatter([float(r["reference_mean"]) for r in group],
                        [float(r["prediction_mean"]) for r in group],
                        label=method, color=colors.get(method), s=28, alpha=.8)
    limits = [float(r[k]) for r in rows for k in ("reference_mean", "prediction_mean")]
    lo, hi = min(limits), max(limits)
    axes[0].plot([lo, hi], [lo, hi], "k--", linewidth=1)
    axes[0].set(xlabel="Mean reference return", ylabel="Mean decoded Q", title="Calibration by cohort")
    axes[1].bar(range(len(rows)), [float(r["mae"]) for r in rows],
                color=[colors.get(r["method"], "#999999") for r in rows])
    axes[1].set(xlabel="Measured cohort", ylabel="Absolute MAE", title="Value discrepancy")
    axes[0].legend(frameon=False)
    fig.patch.set_facecolor("white")
    dest = root/"figures"
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("pdf", "svg", "png"):
        path = dest/f"measured_calibration.{suffix}"
        fig.savefig(path, dpi=300, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1]/"outputs")
    args = parser.parse_args()
    for path in run(args.output_root):
        print(path)

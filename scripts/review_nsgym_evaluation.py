#!/usr/bin/env python3
"""Verify existing raw evaluation artifacts and print their actual metrics."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.evaluation_review import inspect, write_review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.evaluation_dir, args.inventory)
    write_review(report, args.output_dir)
    returns = defaultdict(list)
    for row in report["control"]:
        returns[row["environment"]].append(row["episode_return"])
    errors = defaultdict(list)
    for row in report["prediction"]:
        errors[(row["bank_condition"], row["horizon"])].append(row["latent_mse"])
    print(json.dumps(dict(
        status=report["status"], checkpoint_count=report["checkpoint_count"],
        job_count=report["job_count"], status_counts=report["status_counts"],
        control=[dict(environment=json.loads(condition), episodes=len(values),
                      mean_episode_return=mean(values))
                 for condition, values in sorted(returns.items())],
        prediction=[dict(bank_condition=json.loads(condition), horizon=horizon,
                         samples=len(values), mean_latent_mse=mean(values))
                    for (condition, horizon), values in sorted(errors.items())],
        paired_comparison_rows=report["paired_comparison_rows"],
        problems=report["problems"], output_dir=str(args.output_dir)), indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

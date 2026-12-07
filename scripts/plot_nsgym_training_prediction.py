#!/usr/bin/env python3
"""Plot measured in-training fixed-bank prediction records with existing SVG code."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tdmpc2'))
from research.dynamics_shift.coverage_plot import render_control_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, action='append', required=True,
                        help='Completed run training_prediction.csv; repeat for methods/seeds')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Output already exists')
    rows = []
    for path in args.input:
        with path.open(newline='') as stream:
            for item in csv.DictReader(stream):
                if item.get('subset') != 'monitor':
                    parser.error(f'Only monitor subset rows are supported: {path}')
                rows.append(dict(item, evaluation_environment=(
                    item['bank_label']+' / H'+item['horizon']+' / '+item['bank_condition']),
                    mean_return=item['mean_latent_mse']))
    if not rows:
        parser.error('No measured prediction records')
    args.output_dir.mkdir(parents=True)
    for x, stem, label in (('environment_steps', 'training-prediction-environment-',
                           'Environment steps'),
                          ('optimizer_steps', 'training-prediction-optimizer-',
                           'Dynamics optimizer steps')):
        grouped = defaultdict(list)
        for item in rows:
            grouped[(item['evaluation_environment'], item['method'], item[x])].append(
                float(item['mean_return']))
        points = [dict(evaluation_environment=condition, method=method,
                       mean_return=statistics.mean(values), seed_count=len(values),
                       **{x: step}) for (condition, method, step), values in grouped.items()]
        render_control_summary(points, args.output_dir, title='Training monitor latent MSE',
            y_label='Mean latent MSE', y_min_zero=True, stem_prefix=stem,
            x_field=x, x_label=label)


if __name__ == '__main__':
    main()

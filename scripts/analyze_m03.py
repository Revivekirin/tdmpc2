#!/usr/bin/env python3
"""Render M03 figures from completed evaluations and recorded training updates."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tdmpc2'))
from research.dynamics_shift.coverage_plot import render_control_summary


def rows(path):
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        if data:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def figure(data, output, *, x, y, prefix, title, ylabel, zero=False):
    usable = []
    for item in data:
        if item.get(x) in (None, '') or item.get(y) in (None, ''):
            continue
        usable.append(dict(method=item['method'],
                           evaluation_environment=item['series'],
                           mean_return=item[y], **{x: item[x]}))
    if usable:
        render_control_summary(usable, output, title=title, y_label=ylabel,
                               stem_prefix=prefix, y_min_zero=zero,
                               x_field=x, x_label=x.replace('_', ' '))


def budget_decisions(control, episodes):
    """Apply the preregistered M03 rules only to complete measured A trajectories."""
    series = defaultdict(dict)
    for item in control:
        if not item['group'].startswith('env10k'):
            continue
        mode = json.loads(item['evaluation_environment'])['mode']
        key = (item['group'], item['method'])
        series[key][(mode, int(item['environment_steps']))] = item
    paired = defaultdict(lambda: defaultdict(dict))
    for item in episodes:
        if not item['group'].startswith('env10k') or int(item['environment_steps']) not in (7500, 10000):
            continue
        if json.loads(item['evaluation_environment'])['mode'] != 'fixed':
            continue
        key = (item['group'], item['method'], int(item['adaptation_seed']))
        paired[key][int(item['environment_steps'])][int(item['evaluation_seed'])] = float(item['episode_return'])
    decisions = []
    for (group, method), values in sorted(series.items()):
        required = [('fixed', step) for step in (3000, 5000, 7500, 10000)]
        required += [('nominal', step) for step in (3000, 5000, 7500, 10000)]
        if any(key not in values or int(values[key]['adaptation_seed_count']) != 3
               or int(values[key]['evaluation_episode_count']) != 60 for key in required):
            decisions.append(dict(group=group, method=method,
                                  status='INCOMPLETE_EVALUATION', recommended_budget='',
                                  extension_trigger=''))
            continue
        maximum = max(float(values['fixed', step]['mean_return'])
                      for step in (3000, 5000, 7500, 10000))
        nominal_3000 = float(values['nominal', 3000]['mean_return'])
        acceptable = [step for step in (3000, 5000, 7500, 10000)
                      if float(values['fixed', step]['mean_return']) >= maximum-0.05*abs(maximum)
                      and float(values['nominal', step]['mean_return']) >=
                          nominal_3000-0.05*abs(nominal_3000)]
        seed_gains = []
        for (sample_group, sample_method, _seed), budgets in paired.items():
            if (sample_group, sample_method) != (group, method):
                continue
            before, after = budgets.get(7500, {}), budgets.get(10000, {})
            if len(before) == len(after) == 20 and before.keys() == after.keys():
                seed_gains.append((statistics.mean(after.values())-statistics.mean(before.values()),
                                   statistics.mean(before.values())))
        extension = ('INSUFFICIENT_PAIRED_SEEDS' if len(seed_gains) != 3 else
                     'YES' if (sum(gain > 0 for gain, _ in seed_gains) >= 2 and
                               statistics.median(gain for gain, _ in seed_gains) >
                               0.05*statistics.median(abs(before) for _, before in seed_gains)) else 'NO')
        decisions.append(dict(group=group, method=method,
                              status='READY' if acceptable else 'NO_BUDGET_SATISFIES_RULE',
                              recommended_budget=min(acceptable) if acceptable else '',
                              extension_trigger=extension))
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--m03-root', type=Path, required=True)
    parser.add_argument('--evaluation', action='append',
                        help='GROUP=completed evaluation directory; repeat per experiment/condition')
    parser.add_argument('--evaluation-root', type=Path,
                        help='Directory of completed GROUP-nominal and GROUP-shifted evaluations')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    evaluations = list(args.evaluation or [])
    if args.evaluation_root:
        evaluations += [path.name.rsplit('-', 1)[0]+'='+str(path)
                        for path in sorted(args.evaluation_root.iterdir())
                        if path.is_dir() and path.name.endswith(('-nominal', '-shifted'))]
        expected = {f'{experiment}-{condition}-{bank}'
                    for experiment in ('env10k', 'utd10', 'utd5', 'fixed-replay')
                    for condition in ('torso_mass_1p5', 'bthigh_damping_0p5')
                    for bank in ('nominal', 'shifted')}
        found = {Path(spec.partition('=')[2]).name for spec in evaluations}
        if expected - found:
            parser.error('Missing completed M03 evaluations: '+', '.join(sorted(expected-found)))
    if not evaluations:
        parser.error('Provide completed evaluations')
    if args.output_dir.exists():
        parser.error('Output already exists')
    inventory = {item['checkpoint_id']: item for item in json.loads(args.inventory.read_text())}
    control, prediction, episodes = [], [], []
    for spec in evaluations:
        group, separator, directory = spec.partition('=')
        if not separator or not group:
            parser.error('--evaluation must be GROUP=DIR')
        directory = Path(directory)
        status = json.loads((directory/'execution_status.json').read_text())
        if not status or any(item['status'] != 'PASS' for item in status.values()):
            parser.error(f'Incomplete evaluation: {directory}')
        for item in rows(directory/'tables/control_summary.csv'):
            control.append(dict(group=group, **item,
                                series=group+' / '+item['evaluation_environment']))
        for item in rows(directory/'tables/prediction_summary.csv'):
            prediction.append(dict(group=group, **item,
                                   series=group+' / '+item['bank_condition']+' / H'+item['horizon']))
        for item in rows(directory/'tables/control_episodes.csv'):
            episodes.append(dict(group=group, **item))
    if not control or not prediction:
        parser.error('Completed control and prediction summaries are required')
    args.output_dir.mkdir(parents=True)
    save(args.output_dir/'control_summary.csv', control)
    save(args.output_dir/'prediction_summary.csv', prediction)
    save(args.output_dir/'budget_decisions.csv', budget_decisions(control, episodes))
    figure(control, args.output_dir, x='environment_steps', y='mean_return',
           prefix='environment-return-', title='M03 held-out control return', ylabel='Mean return')
    figure(control, args.output_dir, x='optimizer_steps', y='mean_return',
           prefix='optimizer-return-', title='M03 held-out control return', ylabel='Mean return')
    figure(prediction, args.output_dir, x='optimizer_steps', y='mean_latent_mse',
           prefix='heldout-prediction-', title='M03 held-out prediction',
           ylabel='Mean latent MSE', zero=True)
    figure([item for item in control if item['group'].startswith('fixed-replay')],
           args.output_dir, x='optimizer_steps', y='mean_return',
           prefix='fixed-replay-return-', title='Fixed replay optimization',
           ylabel='Mean return')
    interval_rows = []
    for item in control:
        if int(item['environment_steps']) != 3000 or not item['method'].startswith('d1-'):
            continue
        interval = 25 if item['group'].startswith('env10k') else (
            10 if item['group'].startswith('utd10') else
            5 if item['group'].startswith('utd5') else None)
        if interval is not None:
            interval_rows.append(dict(item, update_interval=interval,
                series=item['shift_parameter']+' / '+item['evaluation_environment']))
    save(args.output_dir/'update_interval_performance.csv', interval_rows)
    figure(interval_rows, args.output_dir, x='update_interval', y='mean_return',
           prefix='update-interval-return-', title='Online update interval',
           ylabel='Mean return')

    training = []
    counters = {}
    for path in sorted(args.m03_root.rglob('optimizer_updates.jsonl')):
        run = path.parent
        relative = run.relative_to(args.m03_root)
        if len(relative.parts) < 2:
            continue
        experiment, method = relative.parts[:2]
        cumulative_backward = 0
        cumulative_seconds = 0.
        cumulative_samples = 0
        for line in path.read_text().splitlines():
            update = json.loads(line)
            step = update['dynamics_optimizer_step']
            if type(step) is not int:
                raise ValueError(f'Missing optimizer step in {path}')
            cumulative_backward += (update.get('backward_count') or 0)
            cumulative_seconds += (update.get('optimizer_runtime_seconds') or 0.)
            cumulative_seconds += (update.get('q_optimizer_runtime_seconds') or 0.)
            cumulative_samples += (update.get('valid_real_transitions') or 0)
            counters[(run.resolve(), step)] = (cumulative_backward, cumulative_seconds,
                                                cumulative_samples)
            training.append(dict(experiment=experiment, method=method, run=str(relative),
                environment_steps=update['environment_step'], optimizer_steps=step,
                dynamics_loss=update.get('dynamics_loss'), q_loss=update.get('q_loss'),
                gradient_norm=update.get('dynamics_raw_gradient_norm'),
                parameter_update_norm=update.get('dynamics_parameter_update_norm'),
                cumulative_backward_count=cumulative_backward,
                cumulative_optimizer_seconds=cumulative_seconds,
                cumulative_sampled_transitions=cumulative_samples))
    save(args.output_dir/'optimizer_updates.csv', training)
    grouped = defaultdict(list)
    for item in training:
        for metric in ('dynamics_loss', 'gradient_norm', 'parameter_update_norm'):
            if item[metric] is not None:
                grouped[(item['experiment'], item['method'], item['optimizer_steps'], metric)].append(float(item[metric]))
    means = [dict(series=experiment+' / '+metric, method=method,
                  optimizer_steps=step, mean_return=statistics.mean(values),
                  seed_count=len(values))
             for (experiment, method, step, metric), values in sorted(grouped.items())]
    save(args.output_dir/'optimizer_trajectory.csv', means)
    for metric, title in (('dynamics_loss', 'Training prediction loss'),
                          ('gradient_norm', 'Raw dynamics gradient norm'),
                          ('parameter_update_norm', 'Dynamics parameter update norm')):
        figure([item for item in means if item['series'].endswith(metric)], args.output_dir,
               x='optimizer_steps', y='mean_return', prefix=metric+'-',
               title=title, ylabel=title, zero=True)

    resources = []
    for item in episodes:
        source = inventory.get(item['checkpoint_id'])
        if source is None:
            raise ValueError('Evaluation checkpoint absent from inventory')
        snapshot = Path(source['resolved_path'])
        run = snapshot.parent
        if not (run/'optimizer_updates.jsonl').is_file():
            run = run.parent
        step = source.get('dynamics_optimizer_steps')
        if step is None:
            continue
        count = (0, 0., 0) if step == 0 else counters.get((run.resolve(), step))
        if count is None:
            raise ValueError(f'No exact optimizer counter for {snapshot}')
        resources.append(dict(group=item['group'], method=item['method'],
            checkpoint_id=item['checkpoint_id'], evaluation_seed=item['evaluation_seed'],
            evaluation_environment=item['evaluation_environment'],
            environment_steps=item['environment_steps'], optimizer_steps=step,
            episode_return=item['episode_return'], backward_count=count[0],
            optimizer_wall_seconds=count[1], sampled_transitions=count[2],
            series=item['group']+' / '+item['evaluation_environment']))
    save(args.output_dir/'resource_performance.csv', resources)
    resource_groups = defaultdict(list)
    for item in resources:
        resource_groups[(item['series'], item['method'], item['checkpoint_id'],
                         item['backward_count'], item['optimizer_wall_seconds'])].append(
                             float(item['episode_return']))
    resource_means = [dict(series=series, method=method, checkpoint_id=checkpoint,
                           backward_count=backward, optimizer_wall_seconds=seconds,
                           mean_return=statistics.mean(values), episode_count=len(values))
                      for (series, method, checkpoint, backward, seconds), values
                      in resource_groups.items()]
    save(args.output_dir/'resource_performance_summary.csv', resource_means)
    for x, prefix in (('backward_count', 'backward-return-'),
                      ('optimizer_wall_seconds', 'optimizer-time-return-')):
        figure(resource_means, args.output_dir, x=x, y='mean_return', prefix=prefix,
               title='M03 held-out control return', ylabel='Episode return')
    print(json.dumps(dict(evaluation_groups=len(evaluations),
                          control_rows=len(control), prediction_rows=len(prediction),
                          optimizer_rows=len(training), resource_rows=len(resources)), indent=2))


if __name__ == '__main__':
    main()

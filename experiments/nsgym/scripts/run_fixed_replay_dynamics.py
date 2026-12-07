#!/usr/bin/env python3
"""Optimize D1 Adam/SAM on one immutable shifted adaptation replay."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import run_dynamics_only_ttt as online

ROOT = online.ROOT
sys.path.insert(0, str(ROOT/'tdmpc2'))

from research.dynamics_shift.fixed_replay import load_fixed_replay
from research.dynamics_shift.training_protocol import (
    TrainingProtocol, model_snapshot, normalize_update_record, require_clean_revision,
)


def readback(replay_run: Path, severity: float):
    with (replay_run/'online_steps.csv').open(newline='') as stream:
        first = next(csv.DictReader(stream))
    actual, nominal = float(first['actual_parameter']), float(first['nominal_parameter'])
    if abs(actual - severity * nominal) > 1e-8:
        raise ValueError('Fixed replay physical readback differs from selected severity')
    return actual, nominal


def sources(args):
    result = online.source_hashes(SimpleNamespace(config=args.config))
    for path in (Path(__file__), ROOT/'tdmpc2/research/dynamics_shift/fixed_replay.py',
                 ROOT/'tdmpc2/research/dynamics_shift/training_protocol.py',
                 args.fixed_replay_config, args.training_protocol):
        resolved = path.resolve(strict=True)
        result[str(resolved.relative_to(ROOT))] = online.digest(resolved)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True,
                        help='Existing D1 online optimizer settings')
    parser.add_argument('--fixed-replay-config', type=Path, required=True)
    parser.add_argument('--training-protocol', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--replay-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parameter', required=True)
    parser.add_argument('--severity', type=float, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--strategy', choices=('adam', 'sam_adam'), required=True)
    parser.add_argument('--sam-radius', type=float, default=0.)
    parser.add_argument('--sampling-reference', type=Path,
                        help='Adam completion.json whose bank and sample-order hashes must match')
    args = parser.parse_args()
    protocol = TrainingProtocol.load(args.training_protocol)
    fixed = json.loads(args.fixed_replay_config.read_text())
    milestones = fixed.get('optimizer_milestones')
    if (fixed.get('version') != 1 or fixed.get('source_transitions') != 3000 or
            milestones != [0, 118, 294, 398, 588] or
            args.output.exists() or
            (args.strategy == 'adam' and args.sam_radius != 0.) or
            (args.strategy == 'sam_adam' and args.sam_radius <= 0.)):
        parser.error('Invalid fixed replay protocol, optimizer choice, or existing output')
    revision = require_clean_revision(ROOT)
    online.dependencies()
    import torch

    config = online.configuration(SimpleNamespace(config=args.config, command='run'))
    if args.seed not in config['adaptation_seeds'] or not any(
            condition['parameter'] == args.parameter and
            condition['severity'] == args.severity for condition in config['conditions']):
        parser.error('Condition or seed is outside the existing study grid')
    agent, metadata = online.load_agent(SimpleNamespace(checkpoint=args.checkpoint,
                                                        synthetic=False))
    records, replay_sources = load_fixed_replay(args.replay_run,
        parameter=args.parameter, severity=args.severity, adaptation_seed=args.seed,
        expected_nominal_sha256=online.SHA)
    if len(records) != fixed['source_transitions']:
        raise ValueError('Fixed replay source has the wrong interaction budget')
    actual, nominal = readback(args.replay_run, args.severity)
    online.seeded(args.seed)
    config['predictor_update_strategy'] = args.strategy
    config['sam_radius'] = args.sam_radius
    identity = dict(parameter=args.parameter, severity=args.severity,
                    adaptation_seed=args.seed, schedule='fixed',
                    method='dynamics_only_fixed_replay', synthetic=False)
    adapter = online.make_adapter(agent, config, 'decision', args.seed)
    adapter.replay.extend(records)
    adapter.transitions = len(records)
    adapter.replay_step_ids = {id(record): index for index, record in enumerate(records, 1)}
    adapter.diagnostic_interval = protocol.diagnostic_interval
    auxiliary_hash = online.tree_hash(online.aux_state(agent))
    original_model_hash = online.tree_hash(agent.model.state_dict())
    sources_hash = sources(args)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema_version=1, source_revision=revision, identity=identity,
                    configuration=config, fixed_replay_protocol=fixed,
                    training_protocol=protocol.settings,
                    checkpoint_sha256=online.SHA, replay_sources=replay_sources,
                    replay_source_run=str(args.replay_run.resolve()),
                    nominal_checkpoint=str(args.checkpoint.resolve()),
                    initial_model_hash=original_model_hash,
                    source_hashes=sources_hash,
                    environment_interactions_during_optimization=0)
    online.js(args.output/'manifest.json', {**manifest, 'study_identity': identity,
                                            'identity': None})
    sample_digest = hashlib.sha256()
    started = time.perf_counter()
    with (args.output/'optimizer_updates.jsonl').open('x') as log:
        def save_milestone(step: int):
            directory = args.output/f'optimizer-{step:07d}'
            directory.mkdir()
            snapshot = online.snapshot(directory, agent, adapter, config, identity,
                auxiliary_hash, actual, nominal, sources_hash,
                metadata.get('optimizer_sha256'))
            online.js(directory/'manifest.json', {**manifest, 'configuration': {
                **config, 'snapshot_budgets': [len(records)]}})
            online.js(directory/'completion.json', dict(status='PASS', identity=identity,
                transitions=len(records), dynamics_steps=step, q_steps=0,
                snapshot_sha256=online.digest(snapshot),
                replay_source_sha256=[item['sha256'] for item in replay_sources],
                resume='adapter_and_replay_reloadable_no_environment'))

        save_milestone(0)

        def on_update(update):
            step = adapter.gradient_steps
            update['adaptation_seed'] = args.seed
            update['physical_condition'] = dict(parameter=args.parameter,
                                                severity=args.severity)
            update['model_version'] = dict(dynamics=step, q=0)
            sample_digest.update(json.dumps(update['sampled_batch_steps'],
                                            separators=(',', ':')).encode())
            log.write(json.dumps(normalize_update_record(update), allow_nan=False)+'\n')
            log.flush()
            if protocol.update_snapshot_due(step):
                path = args.output/'lightweight'/f'update-{step:07d}.pt'
                size = model_snapshot(path, model=agent.model, identity=identity,
                    environment_step=len(records), dynamics_step=step, q_step=0,
                    parent_sha256=online.SHA, protocol=protocol)
                with (args.output/'lightweight'/'index.jsonl').open('a') as index:
                    index.write(json.dumps(dict(path=str(path),
                        environment_step=len(records), dynamics_optimizer_step=step,
                        q_optimizer_step=0, bytes=size))+'\n')
            if step in milestones[1:]:
                save_milestone(step)

        adapter.update_hook = on_update
        adapter._optimizer_steps(milestones[-1])
    adapter.assert_fixed()
    if online.tree_hash(online.aux_state(agent)) != auxiliary_hash:
        raise AssertionError('Original optimizer or scale changed')
    if sources(args) != sources_hash:
        raise RuntimeError('Source files changed during fixed replay optimization')
    if online.digest(args.checkpoint/'model.pt') != online.SHA:
        raise RuntimeError('Nominal checkpoint changed')
    sample_sha = sample_digest.hexdigest()
    if args.sampling_reference:
        reference = json.loads(args.sampling_reference.read_text())
        if (reference.get('sample_order_sha256') != sample_sha or
                reference.get('replay_source_sha256') != [item['sha256'] for item in replay_sources]):
            raise AssertionError('Adam/SAM fixed replay or sample order differs')
    online.js(args.output/'completion.json', dict(status='PASS', source_revision=revision,
        identity=identity, replay_source_sha256=[item['sha256'] for item in replay_sources],
        sample_order_sha256=sample_sha, environment_interactions_during_optimization=0,
        fixed_replay_transitions=len(records), dynamics_optimizer_steps=adapter.gradient_steps,
        backward_count=adapter.gradient_steps*(2 if args.strategy == 'sam_adam' else 1),
        sampled_transition_count=adapter.gradient_steps*config['batch_size'],
        optimizer_wall_seconds=adapter.update_compute_time,
        total_wall_seconds=time.perf_counter()-started))
    print(json.dumps(dict(status='PASS', source_revision=revision,
                          optimizer_steps=adapter.gradient_steps,
                          sample_order_sha256=sample_sha), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

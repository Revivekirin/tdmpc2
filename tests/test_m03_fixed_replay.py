"""Matched replay keeps Adam/SAM sample order and evaluated snapshots distinct."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tdmpc2'))
sys.path.insert(0, str(ROOT/'experiments/nsgym/scripts'))

import run_dynamics_only_ttt as online
import run_fixed_replay_dynamics as fixed_runner
from research.dynamics_shift.decision import DecisionAdapter
from research.dynamics_shift.fixed_replay import file_sha256, load_fixed_replay
from research.dynamics_shift.checkpoint_audit import audit
from test_research_online_predictor_strategy import _tree_hash


def test_real_source_loader_is_read_only_and_checks_identity():
    run = ROOT/'results/nsgym/dynamics-only-750k-v1/runs/fixed-decision/torso_mass-k1.5-decision-seed42000001'
    if not run.is_dir():
        pytest.skip('Historical replay not available')
    rows, sources = load_fixed_replay(run, parameter='torso_mass', severity=1.5,
        adaptation_seed=42000001, expected_nominal_sha256=online.SHA)
    assert len(rows) == 3000 and len(sources) == 3
    with pytest.raises(ValueError, match='identity'):
        load_fixed_replay(run, parameter='torso_mass', severity=2.,
            adaptation_seed=42000001, expected_nominal_sha256=online.SHA)


def test_fixed_replay_adam_sam_share_batch_order(monkeypatch, tmp_path):
    replay = tmp_path/'replay'
    replay.mkdir()
    manifest = dict(identity=dict(parameter='torso_mass', severity=1.5,
                                  adaptation_seed=42000001, schedule='fixed'),
                    checkpoint_sha256='placeholder',
                    configuration=dict(episodes_per_stream=3))
    (replay/'completion.json').write_text(json.dumps(dict(status='PASS',
        metrics=dict(adaptation_transitions=3000))))
    with (replay/'online_steps.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ['actual_parameter', 'nominal_parameter'])
        writer.writeheader()
        writer.writerow(dict(actual_parameter=9., nominal_parameter=6.))
    for episode in range(3):
        observations = np.arange(1001*17, dtype=np.float32).reshape(1001,17) * 1e-6
        actions = np.full((1000,6), .01 * (episode + 1), dtype=np.float32)
        np.savez(replay/f'online-{episode:03d}.npz', observations=observations,
                 actions=actions)
    checkpoint = tmp_path/'nominal'
    checkpoint.mkdir()
    (checkpoint/'model.pt').write_bytes(b'fixture-nominal')
    nominal_sha = file_sha256(checkpoint/'model.pt')
    manifest['checkpoint_sha256'] = nominal_sha
    (replay/'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(online, 'SHA', nominal_sha)
    monkeypatch.setattr(online, 'torch', torch, raising=False)
    monkeypatch.setattr(online, 'np', np, raising=False)
    monkeypatch.setattr(online, 'DecisionAdapter', DecisionAdapter, raising=False)
    monkeypatch.setattr(online, 'tree_hash', _tree_hash, raising=False)
    monkeypatch.setattr(online, 'dependencies', lambda: None)
    monkeypatch.setattr(online, 'source_hashes', lambda args: {'fixture': 'hash'})
    def agent(_args):
        torch.manual_seed(17)
        return online.tiny_agent(), {'optimizer_sha256': 'fixture'}
    monkeypatch.setattr(online, 'load_agent', agent)
    monkeypatch.setattr(fixed_runner, 'require_clean_revision', lambda root: 'fixture-revision')
    outputs = []
    for strategy, radius in (('adam', 0.), ('sam_adam', .01)):
        output = tmp_path/strategy
        command = ['runner', '--config', str(ROOT/'experiments/nsgym/configs/dynamics_only_ttt.json'),
                   '--fixed-replay-config', str(ROOT/'experiments/nsgym/configs/m03/fixed_replay.json'),
                   '--training-protocol', str(ROOT/'experiments/nsgym/configs/common_training_protocol_v1.json'),
                   '--checkpoint', str(checkpoint), '--replay-run', str(replay),
                   '--output', str(output), '--parameter', 'torso_mass',
                   '--severity', '1.5', '--seed', '42000001',
                   '--strategy', strategy, '--sam-radius', str(radius)]
        if outputs:
            command.extend(['--sampling-reference', str(outputs[0]/'completion.json')])
        monkeypatch.setattr(sys, 'argv', command)
        fixed_runner.main()
        outputs.append(output)
    first, second = (json.loads((path/'completion.json').read_text()) for path in outputs)
    assert first['sample_order_sha256'] == second['sample_order_sha256']
    assert first['dynamics_optimizer_steps'] == second['dynamics_optimizer_steps'] == 588
    assert first['backward_count'] == 588 and second['backward_count'] == 1176
    for output in outputs:
        assert len(list(output.glob('optimizer-*/snapshot-0003000.pt'))) == 5
        assert sum(1 for _ in (output/'optimizer_updates.jsonl').open()) == 588
    report = audit(tmp_path, validate_load=False)
    milestones = sorted(row['dynamics_optimizer_steps'] for row in report['checkpoints']
                        if row['run_id'].startswith('adam/optimizer-'))
    assert milestones == [0, 118, 294, 398, 588]
    assert all(row['evaluation_eligibility'] == 'ELIGIBLE' for row in report['checkpoints']
               if row['run_id'].startswith('adam/optimizer-'))

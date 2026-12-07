"""M03 figures use completed evaluation rows and exact optimizer counters."""

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import analyze_m03


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def test_measured_m03_analysis(monkeypatch, tmp_path):
    training = tmp_path/'m03/env10k/d1-adam/run'
    training.mkdir(parents=True)
    (training/'optimizer_updates.jsonl').write_text(json.dumps(dict(
        dynamics_optimizer_step=1, environment_step=3000, backward_count=1,
        optimizer_runtime_seconds=0.1, valid_real_transitions=64,
        dynamics_loss=0.2, dynamics_raw_gradient_norm=0.3,
        dynamics_parameter_update_norm=0.01))+'\n')
    inventory = tmp_path/'inventory.json'
    inventory.write_text(json.dumps([dict(checkpoint_id='real',
        resolved_path=str(training/'snapshot-0003000.pt'),
        dynamics_optimizer_steps=1)]))
    evaluation = tmp_path/'evaluation'
    (evaluation/'tables').mkdir(parents=True)
    (evaluation/'execution_status.json').write_text('{"job":{"status":"PASS"}}')
    write_csv(evaluation/'tables/control_summary.csv', [dict(
        comparison_group='fixture', method='d1-adam', shift_parameter='torso_mass',
        environment_steps=3000, optimizer_steps=1,
        evaluation_environment=json.dumps(dict(mode='nominal')), mean_return=100)])
    write_csv(evaluation/'tables/prediction_summary.csv', [dict(
        comparison_group='fixture', method='d1-adam',
        environment_steps=3000, optimizer_steps=1,
        bank_condition='nominal', horizon=1, mean_latent_mse=0.02)])
    write_csv(evaluation/'tables/control_episodes.csv', [dict(
        checkpoint_id='real', method='d1-adam', evaluation_seed=43000001,
        evaluation_environment=json.dumps(dict(mode='nominal')), environment_steps=3000,
        episode_return=100)])
    output = tmp_path/'figures'
    monkeypatch.setattr(sys, 'argv', ['analyze_m03.py', '--inventory', str(inventory),
        '--m03-root', str(tmp_path/'m03'), '--evaluation', 'env10k-torso_mass_1p5='+str(evaluation),
        '--output-dir', str(output)])
    analyze_m03.main()
    assert list(output.glob('optimizer-return-*.svg'))
    assert list(output.glob('heldout-prediction-*.svg'))
    assert list(output.glob('backward-return-*.svg'))
    assert len(analyze_m03.rows(output/'resource_performance.csv')) == 1


def test_budget_rule_requires_complete_paired_measurements():
    summary = []
    episodes = []
    for mode in ('nominal', 'fixed'):
        for step in (3000, 5000, 7500, 10000):
            summary.append(dict(group='env10k-torso_mass_1p5', method='d1-adam',
                evaluation_environment=json.dumps(dict(mode=mode)),
                environment_steps=step, adaptation_seed_count=3,
                evaluation_episode_count=60,
                mean_return=100 if mode == 'nominal' else (100 if step < 10000 else 110)))
    decision = analyze_m03.budget_decisions(summary, episodes)[0]
    assert decision['recommended_budget'] == 10000
    assert decision['extension_trigger'] == 'INSUFFICIENT_PAIRED_SEEDS'
    for seed in (42000001, 42000002, 42000003):
        for eval_seed in range(43000001, 43000021):
            for step, value in ((7500, 100), (10000, 110)):
                episodes.append(dict(group='env10k-torso_mass_1p5', method='d1-adam',
                    evaluation_environment=json.dumps(dict(mode='fixed')),
                    environment_steps=step, adaptation_seed=seed,
                    evaluation_seed=eval_seed, episode_return=value))
    assert analyze_m03.budget_decisions(summary, episodes)[0]['extension_trigger'] == 'YES'

#!/usr/bin/env python3
"""Isolated Dynamics+Q adaptation. No automatic jobs."""
import argparse
from copy import deepcopy
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import run_dynamics_only_ttt as ttt

sys.path.insert(0, str(ttt.ROOT/'tdmpc2'))
from research.dynamics_shift.provenance import compatible_sources

DEFAULT = ttt.ROOT / 'experiments/nsgym/configs/dynamics_q.json'
read, write, digest = ttt.read, ttt.js, ttt.digest


def table(path, data):
    if not data:
        return
    keys = list(dict.fromkeys(k for row in data for k in row))
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(data)


def configuration(path=DEFAULT):
    c = read(path)
    reference = ttt.configuration(argparse.Namespace(config=ttt.DEFAULT, command='run'))
    c.update(onset=reference['onset'], conditions=reference['conditions'], adaptation_seeds=reference['adaptation_seeds'],
             evaluation_seeds=reference['evaluation_seeds'])
    assert c['method'] in ('dynamics_q_118', 'dynamics_q_398', 'dh', 'dq1', 'dqh') and type(c['transitions']) is int and c['transitions'] > 0 and c['horizon'] == 1000
    assert (c['batch_size'], c['warmup'], c['update_every']) == (64, 64, 25)
    assert c['capacity'] >= max(c['batch_size'], c['warmup']) and c['collection_eval_mode'] is True
    assert c['adaptation_seeds'] == [42000001, 42000002, 42000003]
    assert c['evaluation_seeds'] == list(range(43000001, 43000021))
    assert len(c['conditions']) == 12
    if c.get('environment_mode', 'fixed') not in ('fixed', 'nominal'):
        raise ValueError('Unsupported environment mode')
    if c.get('freeze_q', False) and c['method'] != 'dh':
        raise ValueError('Only DH can freeze Q')
    research_methods = {
        'dh': ('multi_step_imagined_dynamics_consistency', 'replay_encoded_critic', True),
        'dq1': ('one_step_dynamics_consistency', 'imagined_multi_position_critic', False),
        'dqh': ('multi_step_imagined_dynamics_consistency', 'imagined_multi_position_critic', False),
    }
    if c['method'] in research_methods:
        dynamics, critic, frozen = research_methods[c['method']]
        if (c.get('dynamics_objective'), c.get('critic_objective'), c.get('freeze_q')) != (dynamics, critic, frozen):
            raise ValueError('Method objective/Q-freeze contract mismatch')
        if (c.get('rollout_horizon'), c.get('temporal_discount'), c.get('normalization_mode')) != (3, .5, 'horizon'):
            raise ValueError('Eight-method comparison requires the existing B/D horizon and weighting')
        expected_input = 'none_q_frozen' if frozen else 'detached_imagined_latent_per_position'
        if c.get('q_gradient_input') != expected_input:
            raise ValueError('Method Q gradient input differs from the existing B/D definition')
    for k in ('dynamics_lr', 'q_lr', 'eps', 'consistency_coef', 'value_coef', 'dynamics_grad_clip', 'q_grad_clip'):
        assert math.isfinite(c[k]) and c[k] > 0
    assert c['betas'] == [0.9, 0.999]
    return c, reference


def identities(c):
    return [dict(**condition, adaptation_seed=seed, method=c['method'],
                 schedule=c.get('environment_mode', 'fixed'))
            for condition in c['conditions'] for seed in c['adaptation_seeds']]


def name(i):
    return f"{i['parameter']}-k{float(i['severity']):g}-dynamics-q-seed{i['adaptation_seed']}"


def sources():
    paths = [Path(__file__), DEFAULT, ttt.ROOT/'tdmpc2/common/dynamics_q.py',
             ttt.ROOT/'tdmpc2/common/math.py', ttt.ROOT/'tdmpc2/common/world_model.py',
             ttt.ROOT/'tdmpc2/tdmpc2.py', ttt.ROOT/'tdmpc2/common/layers.py',
             ttt.ROOT/'tdmpc2/envs/nsgym/severity.py', ttt.ROOT/'tdmpc2/envs/nsgym/halfcheetah.py',
             Path(ttt.__file__),
             ttt.ROOT/'experiments/nsgym/scripts/training_support.py', ttt.DEFAULT,
             ttt.ROOT/'experiments/nsgym/configs/physical_severity_grid.yaml',
             ttt.ROOT/'experiments/nsgym/configs/evaluation_seed_splits.yaml',
             *[ttt.ROOT/'tdmpc2/research/dynamics_shift'/name for name in
               ('dynamics_critic.py', 'predictor_update.py', 'objectives.py',
                'replay.py', 'schedule.py', 'runner.py', 'audit.py')]]
    return {str(p.relative_to(ttt.ROOT)): digest(p) for p in paths}


def sources_match(recorded):
    return compatible_sources(recorded, sources())


def open_stage(output, manifest, resume=False):
    out = Path(output)
    if resume:
        recorded = read(out/'manifest.json')
        assert (compatible_sources(recorded.get('source_hashes', {}),manifest['source_hashes']) and
                {k:v for k,v in recorded.items() if k!='source_hashes'} ==
                {k:v for k,v in manifest.items() if k!='source_hashes'}), 'Resume configuration/source/input mismatch'
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out/'manifest.json', manifest)
    return out


def finish(out, data):
    p = out/'completion.json'
    if p.exists():
        p.rename(out/f'completion-attempt-{uuid4().hex[:8]}.json')
    write(p, data)


def destination(out, label):
    p = out/label
    if (p/'completion.json').is_file() and read(p/'completion.json')['status'] == 'PASS':
        return p, True
    if p.exists():
        p.rename(out/f'interrupted-{label}-{uuid4().hex[:8]}')
    p.mkdir()
    return p, False


def cpu_agent():
    """Real WorldModel/Q implementation with small CPU dimensions, no research results."""
    from types import SimpleNamespace, MethodType
    import torch
    from common.world_model import WorldModel
    from tdmpc2 import TDMPC2
    cfg = SimpleNamespace(multitask=False, episodic=False, obs='state', obs_shape={'state': (17,)},
                          num_enc_layers=2, enc_dim=16, latent_dim=16, mlp_dim=16, action_dim=6,
                          task_dim=0, simnorm_dim=8, num_q=5, num_bins=101, vmin=-10., vmax=10.,
                          bin_size=.2, dropout=.01, log_std_min=-10., log_std_max=2., tau=.01)
    agent = SimpleNamespace(cfg=cfg, model=WorldModel(cfg), discount=.995, device=torch.device('cpu'))
    agent._td_target = MethodType(TDMPC2._td_target, agent)
    return agent


def optimizer_record(adapter):
    result = {}
    for label, opt in [('dynamics', adapter.dynamics_optimizer), ('q', adapter.q_optimizer)]:
        g = opt.param_groups[0]
        result[label] = dict(lr=g['lr'], betas=list(g['betas']), eps=g['eps'], weight_decay=g['weight_decay'],
                             parameter_count=sum(p.numel() for p in g['params']), initialization='fresh')
    return result


def save_online_snapshot(out, agent, adapter, c, identity, metadata, initial_model_hash,
                         auxiliary_hash, actual_parameter, nominal_parameter):
    """Evaluation-only snapshot after an observed transition and its due updates."""
    import torch
    from training_support import tree_hash
    assert (adapter.q_steps == adapter.target_steps == adapter.dynamics_steps if adapter.train_q
            else adapter.q_steps == adapter.target_steps == 0)
    assert adapter.dynamics_steps == adapter.schedule.expected_updates(adapter.transitions) - adapter.sequence_skips
    adapter.assert_fixed()
    state = adapter.state_dict()
    payload = dict(identity=identity, configuration=c, checkpoint_sha256=ttt.SHA,
        checkpoint_optimizer_sha256=metadata.get('optimizer_sha256'),
        checkpoint_config=metadata['config'], model=agent.model.state_dict(), adapter=state,
        fixed_hash=tree_hash(adapter.fixed_state()), initial_model_hash=initial_model_hash,
        original_optimizer_hash=auxiliary_hash, source_hashes=sources(),
        strategy=adapter.update_strategy, sam_radius=adapter.sam_radius,
        transitions=adapter.transitions, predictor_optimizer_steps=adapter.dynamics_steps,
        critic_optimizer_steps=adapter.q_steps, target_q_steps=adapter.target_steps,
        replay_provenance=dict(size=len(adapter.replay), sha256=tree_hash(state['replay']),
                               last_sample_steps=list(adapter.last_sample_steps),
                               latest_transition=adapter.replay[-1]['global_step'] if adapter.replay else None),
        physical_readback=dict(actual=float(actual_parameter), nominal=float(nominal_parameter),
                               stage='pre_first_step' if adapter.transitions == 0 else 'post_step'),
        resume='evaluation_only_no_environment_or_planner_state')
    path = out/f'snapshot-{adapter.transitions:07d}.pt'
    torch.save(payload, path)
    restored = torch.load(path, map_location='cpu', weights_only=False)
    assert tree_hash(restored) == tree_hash(payload)
    return path


def train_one(a, c, identity, out, budget):
    import numpy as np
    import torch
    from common.dynamics_q import DynamicsQAdapter, expected_updates
    from common.stage3a import equal_state
    from training_support import tree_hash
    from research.dynamics_shift.runner import AdaptationRunner
    from research.dynamics_shift.training_protocol import TrainingProtocol, model_snapshot, normalize_update_record
    from research.dynamics_shift.training_prediction import TrainingPredictionMonitor
    protocol = TrainingProtocol.load(Path(a.training_protocol)) if a.training_protocol else None
    started = time.perf_counter()
    agent, metadata = ttt.load_agent(argparse.Namespace(checkpoint=a.checkpoint, synthetic=False))
    assert metadata['config']['lr'] == c['q_lr'] == .0003
    assert metadata['config']['value_coef'] == c['value_coef'] == .1
    # The 750k source checkpoint used Q clip 20. New adaptation runs may use
    # their own configured Q clip (10 in E2/E3/E4); the adapter applies it.
    assert metadata['config']['grad_clip_norm'] == 20
    assert metadata['config']['tau'] == .01 and agent.discount == .995
    ttt.seeded(identity['adaptation_seed'])
    initial_model_hash = tree_hash(agent.model.state_dict())
    auxiliary = deepcopy(ttt.aux_state(agent))
    adapter = DynamicsQAdapter(agent, c, identity,
        update_strategy=c.get('predictor_update_strategy', 'adam'), sam_radius=c.get('sam_radius', 0.))
    monitor = (TrainingPredictionMonitor(agent.model,
        nominal_bank=a.nominal_bank_dir, shifted_bank=a.shifted_bank_dir,
        parameter=identity['parameter'], severity=identity['severity'],
        adaptation_seed=identity['adaptation_seed'], method=identity['method'],
        optimizer=adapter.update_strategy,
        nominal_sha256=ttt.SHA, dynamics_horizon=(c.get('rollout_horizon', 1)
            if c.get('dynamics_objective') == 'multi_step_imagined_dynamics_consistency' else 1),
        settings=read(a.prediction_monitor_config)) if getattr(a, 'prediction_monitor_config', None) else None)
    monitor_sources = ({str(path.resolve()): digest(path) for path in
        (a.prediction_monitor_config,
         ttt.ROOT/'tdmpc2/research/dynamics_shift/training_prediction.py',
         ttt.ROOT/'tdmpc2/research/dynamics_shift/prediction_metrics.py',
         ttt.ROOT/'tdmpc2/research/dynamics_shift/evaluation_bank.py')}
        if monitor else {})
    if protocol:
        adapter.diagnostic_interval = protocol.diagnostic_interval
    if identity['schedule'] == 'nominal' and identity['severity'] != 1.:
        raise ValueError('Nominal environment requires severity=1.0')
    env = ttt.environment(c, identity_condition(identity), identity['schedule'])
    milestones = [step for step in c.get('snapshot_budgets', [budget]) if step <= budget]
    if budget not in milestones:
        milestones.append(budget)
    if protocol:
        milestones = sorted(set(milestones) | {step for step in protocol.environment_milestones
                                               if step <= budget})
    assert milestones == sorted(set(milestones))
    initial_sources = sources()
    write(out/'manifest.json', dict(identity=identity, configuration=c, checkpoint_sha256=ttt.SHA,
        checkpoint_metadata=metadata, initial_model_hash=initial_model_hash,
        initial_fixed_hash=tree_hash(adapter.initial_fixed), original_optimizer_hash=tree_hash(auxiliary),
        optimizers=optimizer_record(adapter), source_hashes=initial_sources, source_revision=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ttt.ROOT, text=True).strip(),
        source_dirty=subprocess.check_output(['git', 'status', '--porcelain'], cwd=ttt.ROOT, text=True),
        nominal_parameter=env.nominal_value, requested_transitions=budget,
        training_protocol=protocol.settings if protocol else None,
        training_protocol_sha256=digest(Path(a.training_protocol)) if protocol else None,
        training_protocol_code_sha256=digest(ttt.ROOT/'tdmpc2/research/dynamics_shift/training_protocol.py')
            if protocol else None,
        prediction_monitor=monitor.bank_sources if monitor else None,
        prediction_monitor_settings=read(a.prediction_monitor_config) if monitor else None,
        prediction_monitor_source_hashes=monitor_sources))
    episodes = []
    episode_return = 0.
    update_log = None
    monitor_log = None
    monitored = set()

    def record_prediction(trigger):
        if monitor is None:
            return
        key = (adapter.transitions, adapter.dynamics_steps)
        if key in monitored:
            return
        for row in monitor.evaluate(environment_step=adapter.transitions,
                optimizer_step=adapter.dynamics_steps, q_optimizer_step=adapter.q_steps,
                trigger=trigger):
            monitor_log.write(json.dumps(row, allow_nan=False)+'\n')
        monitor_log.flush()
        monitored.add(key)

    def action(o, t, _ep):
        return agent.act(torch.as_tensor(o, dtype=torch.float32), t0=t == 0, eval_mode=True).numpy()

    def observe(event):
        return adapter.observe(event.observation, event.action, event.next_observation,
                               event.reward, event.terminated, event.truncated,
                               event.episode, event.episode_step,
                               env.readback(), env.nominal_value)

    def reset(_observation, _episode):
        nonlocal episode_return
        episode_return = 0.

    runner = AdaptationRunner(env, action, observe, horizon=c['horizon'],
                              initial_seed=identity['adaptation_seed'], on_reset=reset)
    try:
        monitor_log = (out/'training_prediction.jsonl').open('x') if monitor else None
        if 0 in milestones:
            save_online_snapshot(out, agent, adapter, c, identity, metadata,
                initial_model_hash, tree_hash(auxiliary), env.readback(), env.nominal_value)
        record_prediction('initial')
        with (out/'training.jsonl').open('x') as log:
            update_log = (out/'optimizer_updates.jsonl').open('x') if protocol else None
            if protocol:
                def on_update(update):
                    update['adaptation_seed'] = identity['adaptation_seed']
                    update['physical_condition'] = identity_condition(identity)
                    update['model_version'] = dict(dynamics=adapter.dynamics_steps, q=adapter.q_steps)
                    update_log.write(json.dumps(normalize_update_record(update), allow_nan=False)+'\n')
                    update_log.flush()
                    if protocol.update_snapshot_due(adapter.dynamics_steps):
                        path = out/'lightweight'/f'update-{adapter.dynamics_steps:07d}.pt'
                        size = model_snapshot(path,
                            model=agent.model, identity=identity,
                            environment_step=adapter.transitions,
                            dynamics_step=adapter.dynamics_steps, q_step=adapter.q_steps,
                            parent_sha256=ttt.SHA, protocol=protocol)
                        with (out/'lightweight'/'index.jsonl').open('a') as index:
                            index.write(json.dumps(dict(path=str(path),
                                environment_step=adapter.transitions,
                                dynamics_optimizer_step=adapter.dynamics_steps,
                                q_optimizer_step=adapter.q_steps,bytes=size))+'\n')
                    if monitor and adapter.dynamics_steps % monitor.update_interval == 0:
                        record_prediction('optimizer_interval')
                adapter.update_hook = on_update
            def record_step(event, metrics):
                nonlocal episode_return
                step, ep, t = event.index, event.episode, event.episode_step
                reward, term, trunc, info = event.reward, event.terminated, event.truncated, event.info
                episode_return += float(reward)
                record = dict(global_step=step+1, episode=ep, episode_step=t, adaptation_seed=identity['adaptation_seed'],
                    actual_parameter=env.readback(), nominal_parameter=env.nominal_value, reward=float(reward),
                    episode_return_so_far=episode_return, forward_velocity=float(info['x_velocity']),
                    control_cost=-float(info['reward_ctrl']), action_saturation=float((np.abs(event.action) >= .99).mean()),
                    terminated=bool(term), truncated=bool(trunc), discount=float(agent.discount),
                    dynamics_steps=adapter.dynamics_steps, q_steps=adapter.q_steps, target_steps=adapter.target_steps,
                    replay_size=len(adapter.replay), wall_seconds=time.perf_counter()-started,
                    update_seconds=adapter.update_seconds, metrics=metrics,
                    physical_condition=identity_condition(identity),
                    model_version=dict(dynamics=adapter.dynamics_steps, q=adapter.q_steps),
                    runtime_seconds=time.perf_counter()-started)
                if metrics:
                    record['parameter_drift'] = adapter.parameter_audit()
                log.write(json.dumps(record, allow_nan=False)+'\n')
                if protocol:
                    log.flush()
                if (step+1) % 100 == 0:
                    log.flush()
                    print(f'{name(identity)}: {step+1}/{budget}; dynamics={adapter.dynamics_steps}, Q={adapter.q_steps}', flush=True)
                if term or trunc:
                    episodes.append(dict(episode=ep, steps=t+1, episode_return=episode_return))
                if step+1 in milestones:
                    save_online_snapshot(out, agent, adapter, c, identity, metadata,
                        initial_model_hash, tree_hash(auxiliary), env.readback(), env.nominal_value)
                    record_prediction('environment_milestone')
            runner.run(budget,record_step,close_env=False)
        record_prediction('final')
        count = expected_updates(budget)
        assert adapter.dynamics_steps == count
        assert (adapter.q_steps == adapter.target_steps == count if adapter.train_q
                else adapter.q_steps == adapter.target_steps == 0)
        invariance = adapter.parameter_audit()
        mutable = ('dynamics', 'q', 'target_q') if adapter.train_q else ('dynamics',)
        assert all(row['changed'] == (row['component'] in mutable) for row in invariance)
        assert equal_state(auxiliary, ttt.aux_state(agent)), 'Original optimizer/scale changed'
        assert all(torch.isfinite(p).all() for p in agent.model.parameters())
        path = out/f'snapshot-{budget:07d}.pt'
        payload = torch.load(path, map_location=agent.device, weights_only=False)
        assert digest(Path(a.checkpoint)/'model.pt') == ttt.SHA
        assert digest(Path(a.checkpoint)/'optimizers.pt') == metadata['optimizer_sha256']
        if protocol and sources() != initial_sources:
            raise RuntimeError('Source files changed during training')
        if monitor and any(digest(Path(path)) != expected for path, expected in monitor_sources.items()):
            raise RuntimeError('Prediction monitor source changed during training')
        table(out/'parameter_invariance.csv', invariance)
        table(out/'online_episodes.csv', episodes)
        if monitor:
            table(out/'training_prediction.csv', [json.loads(line) for line in
                (out/'training_prediction.jsonl').read_text().splitlines()])
        write(out/'completion.json', dict(status='PASS', identity=identity, transitions=budget,
            dynamics_steps=count, q_steps=adapter.q_steps,
            total_optimizer_steps=count+adapter.q_steps, target_steps=adapter.target_steps,
            snapshot_sha256=digest(path), initial_model_hash=initial_model_hash,
            final_model_hash=tree_hash(agent.model.state_dict()), fixed_hash=payload['fixed_hash'],
            snapshot_budgets=milestones,
            parameter_invariance=invariance, replay_size=len(adapter.replay),
            wall_seconds=time.perf_counter()-started, update_seconds=adapter.update_seconds,
            heldout_evaluation='NOT_RUN'))
    finally:
        if update_log:
            update_log.close()
        if monitor_log:
            monitor_log.close()
        env.close()


def identity_condition(identity):
    return {k: identity[k] for k in ('parameter', 'severity')}


def train(a, c):
    selected = identities(c)
    if a.command == 'smoke':
        selected = [x for x in selected if x['parameter'] == 'bthigh_damping' and x['severity'] == 2.][:1]
    elif any(x is not None for x in (a.parameter, a.severity, a.seed)):
        assert all(x is not None for x in (a.parameter, a.severity, a.seed)), 'Specify parameter, severity and seed together'
        selected = [x for x in selected if (x['parameter'], x['severity'], x['adaptation_seed']) == (a.parameter, a.severity, a.seed)]
        assert len(selected) == 1, 'Condition outside predefined grid'
    if a.command == 'run' and a.smoke_result is not None:
        s = Path(a.smoke_result)
        assert read(s/'completion.json')['status'] == 'PASS'
        m = read(s/'manifest.json')
        assert m['command'] == 'smoke' and not m['cpu_fixture']
        assert m['configuration'] == c and sources_match(m['source_hashes']) and m['checkpoint_sha256'] == ttt.SHA
    manifest = dict(command=a.command, cpu_fixture=False, configuration=c, identities=selected,
                    source_hashes=sources(), checkpoint_sha256=ttt.SHA,
                    reference=str(Path(a.reference).resolve()), ttt_runs=str(Path(a.ttt_runs).resolve()))
    out = open_stage(a.output, manifest, a.resume)
    passed, failed = [], []
    for i in selected:
        path, skip = destination(out, name(i))
        if skip:
            previous = read(path/'manifest.json')
            assert previous['configuration'] == c and previous['identity'] == i
            assert sources_match(previous['source_hashes']) and previous['checkpoint_sha256'] == ttt.SHA
            done = read(path/'completion.json')
            snapshot = path/f"snapshot-{done['transitions']:07d}.pt"
            assert digest(snapshot) == done['snapshot_sha256']
            passed.append(path.name)
            continue
        try:
            train_one(a, c, i, path, 100 if a.command == 'smoke' else c['transitions'])
            passed.append(path.name)
        except Exception as exc:
            write(path/'failure.json', dict(error=repr(exc)))
            failed.append(dict(identity=path.name, error=repr(exc)))
            print('FAIL', path.name, repr(exc), flush=True)
        else:
            print('PASS', path.name, flush=True)
    status = 'PASS' if len(passed) == len(selected) and not failed else 'PARTIAL'
    finish(out, dict(status=status, completed=passed, failed=failed, expected=len(selected)))
    (out/'DYNAMICS_Q_COMPLETION.md').write_text(
        f'# Dynamics+Q adaptation\n\n{status}: {len(passed)}/{len(selected)} streams. '
        f'Held-out evaluation: NOT_RUN. Failed streams: {json.dumps(failed)}\n')
    return status


def fixture_smoke(a,c):
    import torch
    from common.dynamics_q import DynamicsQAdapter
    torch.set_num_threads(1)
    torch.manual_seed(17)
    agent = cpu_agent()
    identity = dict(parameter='bthigh_damping', severity=2., adaptation_seed=c['adaptation_seeds'][0],
                    method=c['method'], schedule='fixed')
    adapter = DynamicsQAdapter(agent,c,identity)
    o = torch.randn(17)
    for t in range(100):
        action = torch.randn(6).tanh()
        n = o+.01*torch.randn(17)
        adapter.observe(o,action,n,float(n[0]),False,False,0,t,12.,6.)
        o = n
    invariance = adapter.parameter_audit()
    assert all(r['changed'] == (r['component'] in ('dynamics','q','target_q')) for r in invariance)
    assert adapter.dynamics_steps == adapter.q_steps == 2
    with adapter.held_out():
        agent.model.Q(agent.model.encode(o[None],None),action[None],None)
    out = open_stage(a.output,dict(command='smoke',cpu_fixture=True,configuration=c,source_hashes=sources()))
    table(out/'parameter_invariance.csv',invariance)
    finish(out,dict(status='PASS',cpu_fixture=True,transitions=100,dynamics_steps=2,q_steps=2,
                    real_checkpoint_physics='NOT_RUN',metrics=adapter.last_metrics))
    return 'PASS'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['smoke', 'run', 'status'])
    p.add_argument('--config', type=Path, default=DEFAULT)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--reference', type=Path)
    p.add_argument('--ttt-runs', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke-result', type=Path)
    p.add_argument('--parameter', choices=['bthigh_damping', 'torso_mass'])
    p.add_argument('--severity', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--allow-shared-gpu', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--cpu-fixture', action='store_true')
    p.add_argument('--predictor-strategy', choices=['adam', 'sam_adam'])
    p.add_argument('--sam-radius', type=float)
    p.add_argument('--environment-mode', choices=['fixed', 'nominal'])
    p.add_argument('--snapshot-budgets', nargs='+', type=int)
    p.add_argument('--training-protocol', type=Path,
                   help='Versioned common instrumentation and snapshot protocol for new runs')
    p.add_argument('--prediction-monitor-config', type=Path)
    p.add_argument('--nominal-bank-dir', type=Path)
    p.add_argument('--shifted-bank-dir', type=Path)
    a = p.parse_args()
    if any((a.prediction_monitor_config, a.nominal_bank_dir, a.shifted_bank_dir)) and not all((
            a.prediction_monitor_config, a.nominal_bank_dir, a.shifted_bank_dir, a.training_protocol)):
        p.error('Prediction monitoring requires config, both bank directories and training protocol')
    c, _ = configuration(a.config)
    if a.command == 'run' and c.get('training_monitor_required') and not all((
            a.training_protocol, a.prediction_monitor_config,
            a.nominal_bank_dir, a.shifted_bank_dir)):
        p.error('Eight-method training requires common protocol and nominal/shifted prediction monitor')
    if a.predictor_strategy is not None: c['predictor_update_strategy'] = a.predictor_strategy
    if a.sam_radius is not None: c['sam_radius'] = a.sam_radius
    if a.environment_mode is not None: c['environment_mode'] = a.environment_mode
    if c.get('environment_mode') == 'nominal' and (a.severity is None or a.severity != 1.):
        p.error('Nominal environment requires --severity 1.0')
    if a.snapshot_budgets is not None: c['snapshot_budgets'] = a.snapshot_budgets
    if a.training_protocol and a.command == 'run':
        from research.dynamics_shift.training_protocol import TrainingProtocol, require_clean_revision
        TrainingProtocol.load(a.training_protocol)
        require_clean_revision(ttt.ROOT)
    strategy, radius = c.get('predictor_update_strategy', 'adam'), c.get('sam_radius', 0.)
    if strategy not in ('adam', 'sam_adam') or not math.isfinite(radius) or radius < 0 or (strategy == 'adam' and radius != 0):
        p.error('Invalid predictor strategy or SAM radius')
    budgets = c.get('snapshot_budgets')
    if budgets is not None and (budgets != sorted(set(budgets)) or budgets[0] != 0 or budgets[-1] != c['transitions']):
        p.error('Snapshot budgets must span 0 through all transitions')
    if a.command == 'status':
        print(json.dumps(read(a.output/'completion.json') if (a.output/'completion.json').exists() else
                         dict(status='INCOMPLETE', completed_children=len(list(a.output.glob('*/completion.json')))), indent=2))
        return
    if a.cpu_fixture and a.command != 'smoke': p.error('--cpu-fixture is only valid for smoke')
    sys.path.insert(0, str(ttt.ROOT/'tdmpc2'))
    if a.cpu_fixture:
        print(fixture_smoke(a, c))
        return
    missing = [name for name in ('checkpoint', 'reference', 'ttt_runs') if getattr(a, name) is None]
    if missing: p.error('Required: ' + ', '.join('--' + name.replace('_', '-') for name in missing))
    from run_full_joint_rl import gpu_status
    gpu = gpu_status(a.gpu, 8192, a.allow_shared_gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    ttt.dependencies()
    status = train(a, c)
    print(status, flush=True)
    if status != 'PASS': raise SystemExit(1)


if __name__ == '__main__':
    main()

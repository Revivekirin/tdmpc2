#!/usr/bin/env python3
"""Reacher task binding for the unchanged HalfCheetah DynamicsQAdapter.

No automatic batches. A real checkpoint smoke gates every full adaptation run.
"""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile
import numpy as np
import reacher_pipeline as r
import run_dynamics_q as shared

DEFAULT=r.ROOT/'experiments/nsgym/configs/reacher_dynamics_q_v1.json'


def contract(path=DEFAULT):
    binding=r.read(path);base=r.config(r.DEFAULT);c=r.read(shared.DEFAULT)
    assert binding['version']==1 and binding['collection_eval_mode'] is True
    c.update(method='reacher_dynamics_q_v1',task='reacher',transitions=base['snapshot_budgets'][-1],horizon=base['horizon'],
        batch_size=base['batch_size'],warmup=base['warmup'],capacity=base['capacity'],update_every=base['update_every_decisions'],
        dynamics_lr=base['lr'],consistency_coef=base['consistency_coef'],dynamics_grad_clip=base['grad_clip'],
        adaptation_seeds=base['adaptation_seeds'],evaluation_seeds=base['evaluation_seeds'],conditions=r.conditions(base))
    assert c['horizon']==50 and len(c['conditions'])==24 and len(c['adaptation_seeds'])==3
    assert not set(c['adaptation_seeds']) & set(c['evaluation_seeds'])
    assert c['warmup']==c['batch_size']==64 and c['capacity']>=c['transitions']
    assert binding['baseline_config_fingerprint']==r.fingerprint(base)
    return c,base


def count(c,budget):
    from common.dynamics_q import expected_updates
    return expected_updates(budget,max(c['batch_size'],c['warmup']),c['update_every'])


def identities(c,a=None):
    items=[dict(**x,method=c['method'],adaptation_seed=s,schedule='fixed') for x in c['conditions'] for s in c['adaptation_seeds']]
    if a and any(v is not None for v in (a.family,a.severity,a.seed)):
        if any(v is None for v in (a.family,a.severity,a.seed)):raise ValueError('Specify --family, --severity and --seed together')
        items=[x for x in items if (x['family'],x['severity'],x['adaptation_seed'])==(a.family,a.severity,a.seed)]
        if len(items)!=1:raise ValueError('Condition outside predefined grid')
    return items


def label(i):return f"{r.tag(i)}-dynamics-q-seed{i['adaptation_seed']}"
def condition(i):return {k:i[k] for k in ('family','parameter','severity')}
def sources():
    paths=[Path(__file__),DEFAULT,shared.DEFAULT,r.DEFAULT,Path(shared.__file__),Path(r.__file__),
        r.ROOT/'tdmpc2/common/dynamics_q.py',r.ROOT/'tdmpc2/tdmpc2.py',r.ROOT/'tdmpc2/common/world_model.py',
        r.ROOT/'tdmpc2/common/math.py',r.ROOT/'tdmpc2/envs/nsgym/reacher_severity.py',r.ROOT/'experiments/nsgym/scripts/training_support.py']
    return {str(p.relative_to(r.ROOT)):r.sha(p) for p in paths}


def sources_match(recorded):
    return shared.compatible_sources(recorded, sources())


def inventory(a,c,base,require_model=False):
    if a.selection is None:
        raise ValueError('--selection is required')
    selected = r.read(a.selection)
    checkpoint = a.checkpoint or Path(selected['checkpoint'])
    selected = dict(selected, checkpoint=str(checkpoint.resolve()))
    if selected['pipeline_config_fingerprint'] != r.fingerprint(base):
        raise ValueError('Nominal configuration fingerprint mismatch')
    config = selected['configuration']
    if config['task'] != 'nsgym-reacher' or config['action_dim'] != 2:
        raise ValueError('Selected checkpoint is not Reacher')
    available = (checkpoint/'model.pt').is_file() and (checkpoint/'optimizers.pt').is_file()
    if require_model and not available:
        raise FileNotFoundError(checkpoint)
    if available and r.sha(checkpoint/'model.pt') != selected['model_sha256']:
        raise ValueError('Nominal model hash mismatch')
    return selected, dict(status='PASS_METADATA', selection=selected,
        checkpoint_bytes_verified=available, configuration=c, source_hashes=sources())


def plan(a,c):
    items=identities(c,a)
    if a.command=='smoke':items=items[:1]
    n=len(items);b=100 if a.command=='smoke' else c['transitions']
    return dict(task='reacher',conditions=len({(i['family'],i['severity']) for i in items}),streams=n,
        adaptation_seed_count=len({i['adaptation_seed'] for i in items}),transitions_per_stream=b,
        adaptation_environment_transitions=n*b,dynamics_optimizer_steps=n*count(c,b),q_optimizer_steps=n*count(c,b),
        heldout_episodes_per_mode=n*len(c['evaluation_seeds']),heldout_environment_transitions_per_control_mode=n*len(c['evaluation_seeds'])*50,
        prediction_transitions_read_only=n*len(c['evaluation_seeds'])*50,configuration=c,
        note='Training plan only; held-out evaluation is not implemented.')


def cpu_agent():
    from types import SimpleNamespace,MethodType
    import torch
    from common.world_model import WorldModel
    from tdmpc2 import TDMPC2
    cfg=deepcopy(shared.cpu_agent().cfg);cfg.obs_shape={'state':(10,)};cfg.action_dim=2
    agent=SimpleNamespace(cfg=cfg,model=WorldModel(cfg),discount=.95,device=torch.device('cpu'))
    agent._td_target=MethodType(TDMPC2._td_target,agent)
    return agent


def fixture(a,c):
    import torch
    from common.dynamics_q import DynamicsQAdapter
    from common.stage3a import equal_state
    torch.set_num_threads(1);r.seeded(17);agent=cpu_agent();i=identities(c)[0];ad=DynamicsQAdapter(agent,c,i)
    o=torch.randn(10);boundary=None
    for t in range(100):
        ep,et=divmod(t,50);ac=torch.randn(2).tanh();n=o+.01*torch.randn(10)
        ad.observe(o,ac,n,-float(n.square().sum()),False,et==49,ep,et,i['severity'],1.)
        if et==49:
            boundary=n.clone();o=torch.randn(10)+10
        else:o=n
    assert not torch.equal(ad.replay[49]['next_observation'],ad.replay[50]['observation'])
    assert ad.dynamics_steps==ad.q_steps==ad.target_steps==count(c,100)
    audit=ad.parameter_audit();assert all(x['changed']==(x['component'] in ('dynamics','q','target_q')) for x in audit)
    a.output.mkdir(parents=True,exist_ok=False)
    path=a.output/'fixture-roundtrip.pt';torch.save(dict(model=agent.model.state_dict(),adapter=ad.state_dict()),path)
    payload=torch.load(path,weights_only=False);restored=cpu_agent();other=DynamicsQAdapter(restored,c,i)
    # Frozen state must be the original nominal fixture, not a fresh random model.
    restored.model.load_state_dict(ad.initial_model);other=DynamicsQAdapter(restored,c,i)
    restored.model.load_state_dict(payload['model']);other.load_state_dict(payload['adapter'])
    assert equal_state(other.state_dict(),ad.state_dict())
    with other.held_out():other.model.Q(other.model.encode(torch.zeros(1,10),None),torch.zeros(1,2),None)
    r.table(a.output/'parameter_invariance.csv',audit)
    r.write(a.output/'completion.json',dict(status='PASS',cpu_fixture=True,transitions=100,dynamics_steps=ad.dynamics_steps,q_steps=ad.q_steps,
        metrics=ad.last_metrics,real_checkpoint_physics='NOT_RUN',configuration=c,source_hashes=sources()))


def train_one(a,c,base,s,i,out,budget):
    import torch
    from common.dynamics_q import DynamicsQAdapter
    from training_support import tree_hash
    from research.dynamics_shift.runner import AdaptationRunner
    started=time.perf_counter();agent,meta=r.load(s['checkpoint'],base);r.seeded(i['adaptation_seed'])
    assert agent.discount==.95
    aux=tree_hash(shared.ttt.aux_state(agent));ad=DynamicsQAdapter(agent,c,i);e=r.env(condition(i));episodes=[]
    r.write(out/'manifest.json',dict(identity=i,configuration=c,selection=s,source_hashes=sources(),optimizers=shared.optimizer_record(ad),
        checkpoint_metadata=meta,collection_eval_mode=True,episode_horizon=50,nominal_parameter=e.nominal_value))
    episode_return=0.
    def action(o,et,_ep):
        assert np.shape(o)==(10,)
        ac=r.action(agent,o,et)
        assert np.shape(ac)==(2,)
        return ac
    def observe(event):
        return ad.observe(event.observation,event.action,event.next_observation,
                          event.reward,event.terminated,event.truncated,
                          event.episode,event.episode_step,e.readback(),e.nominal_value)
    def reset(_observation,_episode):
        nonlocal episode_return
        episode_return=0.
    runner=AdaptationRunner(e,action,observe,horizon=50,
                            initial_seed=i['adaptation_seed'],on_reset=reset,
                            reset_on=lambda event: bool(event.truncated))
    try:
        with (out/'training.jsonl').open('x') as log:
            def record_step(event,metrics):
                nonlocal episode_return
                t,ep,et=event.index,event.episode,event.episode_step
                ac,n,reward,term,trunc,info=(event.action,event.next_observation,event.reward,
                                             event.terminated,event.truncated,event.info)
                diagnostic=r.step_record(e,ac,n,reward,term,trunc,info)
                episode_return+=reward
                row=dict(global_step=t+1,episode=ep,episode_step=et,dynamics_steps=ad.dynamics_steps,q_steps=ad.q_steps,
                    target_steps=ad.target_steps,replay_size=len(ad.replay),metrics=metrics,**diagnostic)
                log.write(json.dumps(row,allow_nan=False)+'\n')
                if trunc:
                    episodes.append(dict(**i,episode=ep,episode_return=episode_return))
                if (t+1)%100==0:log.flush();print(f'{label(i)}: {t+1}/{budget}; D={ad.dynamics_steps}, Q={ad.q_steps}',flush=True)
            runner.run(budget,record_step,close_env=False)
        assert ad.dynamics_steps==ad.q_steps==ad.target_steps==count(c,budget)
        audit=ad.parameter_audit();assert all(x['changed']==(x['component'] in ('dynamics','q','target_q')) for x in audit)
        assert tree_hash(shared.ttt.aux_state(agent))==aux
        payload=dict(identity=i,configuration=c,selection=s,source_hashes=sources(),model=agent.model.state_dict(),adapter=ad.state_dict(),
            fixed_hash=tree_hash(ad.fixed_state()),original_optimizer_hash=aux,resume='evaluation_only; failed stream restarts, no exact midstream resume')
        snapshot=out/f'snapshot-{budget:07d}.pt';torch.save(payload,snapshot)
        assert tree_hash(torch.load(snapshot,weights_only=False,map_location=agent.device))==tree_hash(payload)
        assert r.sha(Path(s['checkpoint'])/'model.pt')==s['model_sha256']
        assert r.sha(Path(s['checkpoint'])/'optimizers.pt')==meta['optimizer_sha256']
        r.table(out/'online_episodes.csv',episodes);r.table(out/'parameter_invariance.csv',audit)
        r.done(out,identity=i,transitions=budget,dynamics_steps=ad.dynamics_steps,q_steps=ad.q_steps,target_steps=ad.target_steps,
            snapshot=str(snapshot.resolve()),snapshot_sha256=r.sha(snapshot),fixed_hash=payload['fixed_hash'],parameter_invariance=audit,
            wall_seconds=time.perf_counter()-started,update_seconds=ad.update_seconds,replay_size=len(ad.replay),heldout_evaluation='NOT_RUN')
    finally:e.close()


def train(a,c,base,s):
    items=identities(c,a)
    if a.command=='smoke':items=items[:1]
    else:
        assert a.smoke_result,'--smoke-result required'
        d=r.read(a.smoke_result/'completion.json');m=r.read(a.smoke_result/'manifest.json')
        assert d['status']=='PASS' and m['command']=='smoke' and not m['cpu_fixture']
        assert m['configuration']==c and m['selection']['model_sha256']==s['model_sha256'] and sources_match(m['source_hashes'])
    manifest=dict(command=a.command,cpu_fixture=False,configuration=c,selection=s,identities=items,source_hashes=sources())
    out=shared.open_stage(a.output,manifest,a.resume);passed=[];failed=[]
    for i in items:
        target,skip=shared.destination(out,label(i))
        try:
            if skip:
                m=r.read(target/'manifest.json');d=r.read(target/'completion.json')
                assert m['configuration']==c and sources_match(m['source_hashes']) and m['identity']==i
                assert r.sha(target/Path(d['snapshot']).name)==d['snapshot_sha256']
            else:train_one(a,c,base,s,i,target,100 if a.command=='smoke' else c['transitions'])
            passed.append(label(i));print('PASS',label(i),flush=True)
        except Exception:
            trace=traceback.format_exc();shared.write(target/'failure.json',dict(traceback=trace));failed.append(dict(identity=i,traceback=trace))
    shared.finish(out,dict(status='PASS' if not failed else 'PARTIAL',completed=passed,failed=failed,expected=len(items)))
    (out/'REACHER_DQ_COMPLETION.md').write_text(f'# Reacher D+Q {a.command}\n\nCompleted {len(passed)}/{len(items)} streams; failures {len(failed)}. Held-out evaluation NOT_RUN.\n')
    if failed:raise RuntimeError(f'{len(failed)} failed streams; see failure.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['inventory', 'smoke', 'run'])
    p.add_argument('--config', type=Path, default=DEFAULT)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke-result', type=Path)
    p.add_argument('--family', choices=['D0', 'D1', 'M0', 'M1'])
    p.add_argument('--severity', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--cpu-fixture', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--allow-shared-gpu', action='store_true')
    a = p.parse_args()
    c, base = contract(a.config)
    if a.dry_run:
        print(json.dumps(plan(a,c), indent=2))
        return
    if a.cpu_fixture:
        if a.command != 'smoke': p.error('--cpu-fixture requires smoke')
        fixture(a,c)
        return
    selected, info = inventory(a,c,base,require_model=a.command != 'inventory')
    if a.command == 'inventory':
        a.output.mkdir(parents=True,exist_ok=False)
        r.write(a.output/'inventory.json',info)
        r.done(a.output,checkpoint_bytes_verified=info['checkpoint_bytes_verified'])
        return
    from run_full_joint_rl import gpu_status
    gpu = gpu_status(a.gpu,8192,a.allow_shared_gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    if a.command == 'run' and a.smoke_result is None:
        p.error('run requires --smoke-result')
    train(a,c,base,selected)


if __name__ == '__main__':
    main()

"""Reacher experiment primitives. No training or remote jobs on import."""
import csv
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'tdmpc2'))
DEFAULT = ROOT/'experiments/nsgym/configs/reacher_pipeline_v1.json'

def read(p): return json.loads(Path(p).read_text())
def write(p, x):
    with Path(p).open('x') as f: json.dump(x, f, indent=2, allow_nan=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def fingerprint(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def table(p, rr):
    if not rr:raise ValueError(f'No rows for {p}')
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rr)
def csvread(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def config(path):
    c=read(path);splits=[c[k] for k in ('validation_seeds','calibration_seeds','adaptation_seeds','evaluation_seeds')]
    flat=sum(splits,[])
    assert len(set(flat))==len(flat)
    assert c['snapshot_budgets']==sorted(set(c['snapshot_budgets'])) and c['snapshot_budgets'][0]==0
    assert all(b%50==0 for b in c['snapshot_budgets'])
    return c

def conditions(c):
    return [dict(family=f,parameter=p,severity=k) for f,p in c['families'].items() for k in c['severities']]
def tag(cond):return f"{cond['family']}-k{cond['severity']:g}"
def env(cond):
    from envs.nsgym.reacher_severity import SeverityReacher
    return SeverityReacher(parameter=cond['parameter'],severity=cond['severity'])
def seeded(s):
    import torch
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def provenance(c):
    paths=list((ROOT/'experiments/nsgym/scripts').glob('*reacher*.py'))+[ROOT/'tdmpc2/envs/nsgym/reacher_severity.py',ROOT/'tdmpc2/common/decision_ttt.py',ROOT/'tdmpc2/common/stage3a.py',ROOT/'tdmpc2/tdmpc2.py',ROOT/'tdmpc2/common/world_model.py']
    return dict(config=c,config_fingerprint=fingerprint(c),source_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),source_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths},versions={k:importlib.metadata.version(k) for k in ('gymnasium','mujoco','ns_gym','torch','numpy')})
def done(out,**extra):write(out/'completion.json',dict(status='PASS',**extra))
def gate(path,stage,c,selection=None):
    from research.dynamics_shift.provenance import compatible_sources
    p=Path(path)
    assert read(p/'completion.json')['status']=='PASS',f'Incomplete gate: {p}'
    m=read(p/'manifest.json')
    assert m['stage']==stage and m['config_fingerprint']==fingerprint(c),f'Gate config/stage mismatch: {p}'
    if selection:assert m['checkpoint_sha256']==selection['model_sha256']
    for relative,value in m.get('source_hashes',{}).items():
        assert compatible_sources({relative:value},{relative:sha(ROOT/relative)}), f'Source changed after gate: {relative}'
    return m

def selected(path,c):
    s=read(path);cp=Path(s['checkpoint']);assert cp.is_absolute()
    assert sha(cp/'model.pt')==s['model_sha256']
    assert s['pipeline_config_fingerprint']==fingerprint(c)
    return s

def load(cp,c):
    from training_support import load_checkpoint
    a,m=load_checkpoint(cp);cfg=m['config']
    assert cfg['task']=='nsgym-reacher' and cfg['environment_id']=='Reacher-v5'
    assert cfg['action_dim']==2 and cfg['obs_shape']['state']==[10]
    assert cfg['episode_length']==50 and cfg['nsgym']['mode']=='nominal' and cfg['nsgym']['mass_scale']==1
    for package in ('ns_gym','gymnasium','mujoco'):
        assert importlib.metadata.version(package)==m['provenance']['versions'][package],f'Version mismatch: {package}'
    for key in ('validation_seeds','calibration_seeds','adaptation_seeds','evaluation_seeds'):
        assert not set(c[key]) & set(cfg['eval_seeds'])
        assert all(not cfg['seed']<=s<=cfg['seed']+cfg['steps'] for s in c[key])
    def forbidden(*args,**kwargs):raise RuntimeError('Original RL updates forbidden')
    a.update=forbidden;a.optim.step=forbidden;a.pi_optim.step=forbidden;a.model.eval()
    return a,m

def error(a,o,ac,n):
    import torch
    with torch.no_grad():
        tensors=[torch.as_tensor(v,dtype=torch.float32,device=a.device) for v in (o,ac,n)]
        z=a.model.encode(tensors[0],None);target=a.model.encode(tensors[2],None)
        v=(a.model.next(z,tensors[1],None)-target).square().mean().item()
    if not np.isfinite(v):raise FloatingPointError('Nonfinite latent error')
    return v

def action(a,o,t,rng=None):
    import torch
    if a is None:return rng.uniform(-1,1,2).astype(np.float32)
    return a.act(torch.as_tensor(o,dtype=torch.float32),t0=t==0,eval_mode=True).detach().cpu().numpy()

def step_record(e,ac,n,r,term,trunc,info):
    p=e.physical();m=e.unwrapped.model;f=p['force'];limited=m.actuator_forcelimited.astype(bool);bounds=m.actuator_forcerange
    return dict(reward=r,reward_dist=float(info['reward_dist']),reward_ctrl=float(info['reward_ctrl']),
        distance=p['distance'],action_abs=float(np.abs(ac).mean()),action_saturation=float((np.abs(ac)>=.99).mean()),
        force_rms=float(np.sqrt(np.mean(f*f))),force_saturation=float(np.mean((f[limited]<=bounds[limited,0]+1e-6)|(f[limited]>=bounds[limited,1]-1e-6))) if limited.any() else None,
        force_limited_count=int(limited.sum()),actual_parameter=e.readback(),nominal_parameter=e.nominal_value,
        terminated=term,truncated=trunc,**{key:json.dumps(p[key].tolist()) for key in ('q','qvel','qacc','tip','tip_velocity','target','force','ctrl')})

def episode(a,cond,seed,out=None):
    from training_support import tree_hash,learned_state
    before=tree_hash(learned_state(a));seeded(seed);e=env(cond)
    try:
        o,_=e.reset(seed=seed);initial=e.physical()['distance'];obs=[o.copy()];acts=[];rr=[]
        for t in range(50):
            ac=action(a,o,t);n,r,term,trunc,info=e.step(ac)
            row=dict(**cond,seed=seed,t=t,latent_mse=error(a,o,ac,n),**step_record(e,ac,n,r,term,trunc,info))
            rr.append(row);obs.append(n.copy());acts.append(ac.copy());o=n
            if term or trunc:break
        assert len(rr)==50 and not term and trunc
        rec=dict(**cond,seed=seed,episode_return=sum(x['reward'] for x in rr),reward_per_step=np.mean([x['reward'] for x in rr]),
            reward_dist=sum(x['reward_dist'] for x in rr),reward_ctrl=sum(x['reward_ctrl'] for x in rr),
            distance_initial=initial,distance_mean=np.mean([x['distance'] for x in rr]),distance_final=rr[-1]['distance'],distance_min=min(x['distance'] for x in rr),
            latent_mse=np.mean([x['latent_mse'] for x in rr]),action_abs=np.mean([x['action_abs'] for x in rr]),action_saturation=np.mean([x['action_saturation'] for x in rr]),
            force_rms=np.mean([x['force_rms'] for x in rr]),force_saturation=np.mean([x['force_saturation'] for x in rr]) if rr[0]['force_limited_count'] else None,
            force_limited_count=rr[0]['force_limited_count'],actual_parameter=e.readback(),nominal_parameter=e.nominal_value,episode_length=len(rr),terminated=term,truncated=trunc)
        if out:
            filename=f'{tag(cond)}-seed{seed}.npz';np.savez_compressed(out/filename,observations=np.array(obs),actions=np.array(acts))
            rec['data_file']=filename;rec['data_sha256']=sha(out/filename)
        assert tree_hash(learned_state(a))==before
        return rec,rr
    finally:e.close()

def tiny():
    import torch
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self._encoder=torch.nn.Linear(10,8);self._dynamics=torch.nn.Linear(10,8);self._pi=torch.nn.Linear(8,2);self._reward=torch.nn.Linear(8,1);self._Qs=torch.nn.Linear(8,2);self._target_Qs=torch.nn.Linear(8,2);self.register_buffer('norm',torch.ones(1))
        def encode(self,o,task=None):return self._encoder(o)
        def next(self,z,a,task=None):return self._dynamics(torch.cat([z,a],-1))
    class Agent:
        def __init__(self):
            self.model=Model();self.device=torch.device('cpu');self.optim=torch.optim.Adam(self.model.parameters());self.pi_optim=torch.optim.Adam(self.model._pi.parameters());self.scale=torch.nn.Identity()
        def act(self,o,**kwargs):
            with torch.no_grad():return self.model._pi(self.model.encode(o)).tanh()
    seeded(17);return Agent()

def adapter(a,c,method,seed):
    from common.stage3a import EpisodeAdapter
    from common.decision_ttt import DecisionAdapter
    settings=dict(mode='decision_ttt' if method=='decision' else 'frozen',update_granularity='decision' if method=='decision' else 'episode',consistency_steps=1,action_input='commanded',replay_source='fresh_shifted',sampling='uniform_without_replacement',capacity=c['capacity'],batch_size=c['batch_size'],warmup=c['warmup'],lr=c['lr'],updates_per_episode=c['updates_per_episode'],episodes=1,eval_every=1,adaptation_seeds=[seed],evaluation_seeds=c['evaluation_seeds'],update_every_decisions=c['update_every_decisions'],updates_per_decision=1)
    return (DecisionAdapter if method=='decision' else EpisodeAdapter)(a.model,settings,c['consistency_coef'],c['grad_clip'],seed=seed)

def auxiliary(a):return {k:getattr(a,k).state_dict() for k in ('optim','pi_optim','scale') if hasattr(a,k)}

def adapt_one(c,s,out,cond,method,seed,budgets,synthetic=False):
    import torch
    from training_support import tree_hash
    from common.stage3a import equal_state
    from research.dynamics_shift.runner import AdaptationRunner
    out.mkdir(exist_ok=False)
    a=tiny() if synthetic else load(s['checkpoint'],c)[0];ad=adapter(a,c,method,seed);seeded(seed)
    fixed=tree_hash(ad.fixed_state());aux=tree_hash(auxiliary(a));initial=tree_hash(a.model.state_dict());started=time.perf_counter();rr=[];episodes=[]
    identity=dict(**cond,method=method,adaptation_seed=seed)
    def save():
        ad.assert_fixed();assert tree_hash(auxiliary(a))==aux
        payload=dict(identity=identity,config=c,selection=s,synthetic=synthetic,declared_budgets=budgets,adapter=ad.state_dict(),model_hash=tree_hash(a.model.state_dict()),fixed_hash=fixed,aux_hash=aux,wall_seconds=time.perf_counter()-started)
        p=out/f'snapshot-{ad.transitions:07d}.pt';torch.save(payload,p);v=torch.load(p,weights_only=False,map_location='cpu');assert tree_hash(payload)==tree_hash(v)
        # Actual reload into a separate model and prediction equality.
        b=tiny() if synthetic else load(s['checkpoint'],c)[0];bd=adapter(b,c,method,seed);bd.load_state_dict(v['adapter']);assert tree_hash(b.model.state_dict())==payload['model_hash']
        o,ac,n=(tuple(x.numpy() for x in ad.replay[-1]) if ad.replay else (np.zeros(10),np.zeros(2),np.zeros(10)))
        assert error(a,o,ac,n)==error(b,o,ac,n)
        before=tree_hash(bd.state_dict())
        with bd.held_out(allow_in_episode=True):
            try:bd.observe(torch.zeros(10),torch.zeros(2),torch.zeros(10),1)
            except RuntimeError:pass
            else:raise AssertionError('Heldout replay contamination allowed')
            error(b,o,ac,n)
        assert tree_hash(bd.state_dict())==before
        del b,bd
    save();e=env(cond)
    try:
        for ep in range(budgets[-1]//50):
            total=0
            def reset(_observation,_episode):ad.begin_episode()
            def observe(event):
                o,ac,n=event.observation,event.action,event.next_observation
                mse=error(a,o,ac,n);before=ad.gradient_steps
                tensors=tuple(torch.tensor(v,dtype=torch.float32) for v in (o,ac,n))
                ad.observe(*tensors,1);assert equal_state(ad.replay[-1],tensors)
                if event.terminated or event.truncated:ad.end_episode()
                return mse,before
            runner=AdaptationRunner(e,lambda o,t,_ep:action(a,o,t),observe,horizon=50,
                initial_seed=seed if ep==0 else None,on_reset=reset,
                reset_on=lambda _event:False,
                stop_on=lambda event:bool(event.terminated or event.truncated))
            for event,(mse,before) in runner.iter_steps(50):
                t,ac,n,r,term,trunc,info=(event.index,event.action,event.next_observation,
                    event.reward,event.terminated,event.truncated,event.info)
                row=dict(**identity,episode=ep,t=t,transitions=ad.transitions,gradient_updates=ad.gradient_steps,updates_this_transition=ad.gradient_steps-before,preupdate_latent_mse=mse,loss=ad.last_metrics['consistency_loss'] if ad.gradient_steps>before else None,grad_norm=ad.last_metrics['predictor_gradient_norm'] if ad.gradient_steps>before else None,**step_record(e,ac,n,r,term,trunc,info));rr.append(row);total+=r;o=n
                if ad.transitions in budgets:save()
                if term or trunc:break
            assert not ad.in_episode
            episodes.append(dict(**identity,episode=ep,online_return=total))
        ad.assert_fixed();assert tree_hash(auxiliary(a))==aux
        assert all(np.isfinite(r['loss']) and np.isfinite(r['grad_norm']) for r in rr if r['loss'] is not None)
        assert (ad.gradient_steps==0)==(method=='frozen')
        assert (tree_hash(a.model.state_dict())==initial)==(method=='frozen')
        table(out/'online_steps.csv',rr);table(out/'online_episodes.csv',episodes)
        write(out/'manifest.json',dict(identity=identity,config=c,selection=s,synthetic=synthetic))
        done(out,metrics=ad.metrics(),wall_seconds=time.perf_counter()-started,fixed_hash=fixed,auxiliary_hash=aux,model_hash=tree_hash(a.model.state_dict()))
    finally:e.close()
    return read(out/'completion.json')

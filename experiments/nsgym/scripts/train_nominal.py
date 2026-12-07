"""CUDA-only nominal training using the original agent, buffer and replay format."""
import argparse
import json
from pathlib import Path
import time

from research_utils import ROOT, output_dir, metadata, write_json
from training_support import config_from_file, require_cuda, build, checkpoint
import numpy as np
import torch
from common.seed import set_seed


def train(config, destination):
    require_cuda(config['device'])
    # Import lazily: configuration and blocked-host diagnostics do not require the CUDA stack.
    from tdmpc2 import TDMPC2
    from common.buffer import Buffer
    from trainer.online_trainer import OnlineTrainer
    out=output_dir(destination); provenance=metadata(config);write_json(out/'metadata.json',provenance)
    set_seed(config['seed']);cfg,env=build(config)
    agent=TDMPC2(cfg);buffer=Buffer(cfg)
    serializer=OnlineTrainer(cfg,env,agent,buffer,None) # Reuse original to_td, not a copied replay schema.
    updates=0;episode=0;done=True;tds=[];last_checkpoint=None
    started=time.perf_counter();metrics_path=out/'training.jsonl'
    try:
        for step in range(cfg.steps):
            if done:
                if tds: buffer.add(torch.cat(tds))
                obs=env.reset(seed=cfg.seed+episode);episode+=1
                tds=[serializer.to_td(obs)]
            action=agent.act(obs,t0=len(tds)==1) if step>cfg.seed_steps else env.rand_act()
            obs,reward,done,info=env.step(action)
            if info['terminated'] and not cfg.episodic:raise ValueError('Unexpected true termination in continuing-task configuration')
            tds.append(serializer.to_td(obs,action,reward,info['terminated']))
            if not torch.isfinite(obs).all() or not torch.isfinite(reward):raise ValueError('Non-finite rollout')
            metrics={}
            if step>=cfg.seed_steps:
                if buffer.num_eps==0:raise RuntimeError('No complete seed episode in replay')
                # Match OnlineTrainer: seed_steps pretraining updates at zero-based
                # step==seed_steps, then one update per subsequent transition.
                count=cfg.seed_steps if step==cfg.seed_steps else 1
                for _ in range(count):
                    metrics={k:float(v) for k,v in agent.update(buffer).items()};updates+=1
                    if not all(np.isfinite(v) for v in metrics.values()):raise ValueError('Non-finite optimizer metrics')
                if not all(torch.isfinite(p).all() for p in agent.model.parameters()):raise ValueError('Non-finite model parameters')
            transitions=step+1
            with metrics_path.open('a') as f:
                f.write(json.dumps(dict(environment_transitions=transitions,gradient_updates=updates,
                    training_wall_seconds=time.perf_counter()-started,**metrics),allow_nan=False)+'\n')
            if transitions%cfg.checkpoint_freq==0 or transitions==cfg.steps:
                last_checkpoint=checkpoint(agent,cfg,out,transitions,updates,provenance)
        # Retain the final trajectory even when the explicit transition budget cuts an episode short.
        if len(tds)>cfg.horizon:buffer.add(torch.cat(tds))
        write_json(out/'completion.json',dict(integration='PASS',environment_transitions=cfg.steps,
            gradient_updates=updates,seed_exploration_transitions=cfg.seed_exploration_transitions,checkpoint=str(last_checkpoint),smoke=cfg.smoke))
        return last_checkpoint
    finally:env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'experiments/nsgym/configs/train_nominal.yaml')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--check-config',action='store_true')
    args=parser.parse_args()
    config=config_from_file(args.config,args.smoke)
    if args.check_config:print(json.dumps(config,indent=2));return
    print(train(config,args.output or config['output']))

if __name__=='__main__':main()

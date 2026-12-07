"""Reacher binding tests using the unchanged real WorldModel and D+Q adapter."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/nsgym/scripts'))
sys.path.insert(0,str(ROOT/'tdmpc2'))
import torch
import run_reacher_dynamics_q as q
from common.dynamics_q import DynamicsQAdapter
from common.stage3a import equal_state

class ReacherDQ(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        torch.manual_seed(123);self.c,self.base=q.contract();self.agent=q.cpu_agent()
        self.i=q.identities(self.c)[0];self.ad=DynamicsQAdapter(self.agent,self.c,self.i)
    def observe(self,n):
        for t in range(self.ad.transitions,n):
            ep,et=divmod(t,50)
            self.ad.observe(torch.ones(10)*ep,torch.zeros(2),torch.ones(10)*(ep+.5),-1.,False,et==49,ep,et,self.i['severity'],1.)
    def test_full_update_schedule_and_reset_boundaries(self):
        self.observe(10000)
        self.assertEqual(self.ad.dynamics_steps,q.count(self.c,10000))
        self.assertEqual(self.ad.q_steps,398);self.assertEqual(self.ad.target_steps,398)
        self.assertEqual(sum(x['truncated'] for x in self.ad.replay),200)
        self.assertFalse(torch.equal(self.ad.replay[49]['next_observation'],self.ad.replay[50]['observation']))
        self.assertEqual(len(self.ad.replay),10000)
    def test_time_limit_bootstrap_uses_actual_next_encoding(self):
        self.observe(64);batch=list(self.ad.replay)
        original=self.agent.model.Q
        def value(z,a,task,return_type='min',target=False,**kwargs):
            return torch.full((len(z),1),4.) if target else original(z,a,task,return_type=return_type,**kwargs)
        with patch.object(self.agent.model,'Q',side_effect=value):
            dyn,loss,logits,target=self.ad.losses(batch)
        self.assertEqual(logits.shape,(5,64,101));self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(target[49]),-1+.95*4,places=5)
    def test_gradients_ema_and_frozen_state(self):
        self.observe(74);before=deepcopy(self.agent.model._target_Qs_params.state_dict());self.observe(75)
        online=self.agent.model._detach_Qs_params.state_dict()
        for k,v in self.agent.model._target_Qs_params.state_dict().items():
            if isinstance(v,torch.Tensor):torch.testing.assert_close(v,before[k].lerp(online[k],.01))
        changed={x['component']:x['changed'] for x in self.ad.parameter_audit()}
        self.assertEqual(changed,dict(encoder=False,dynamics=True,reward=False,q=True,target_q=True,actor=False))
    def test_heldout_and_roundtrip(self):
        self.observe(100);snapshot=deepcopy(self.ad.state_dict())
        with self.ad.held_out():
            with self.assertRaises(RuntimeError):self.observe(101)
            with self.assertRaises(RuntimeError):self.ad.update()
        self.ad.load_state_dict(snapshot);self.assertTrue(equal_state(snapshot,self.ad.state_dict()))
    def test_grid_and_disjoint_seeds(self):
        self.assertEqual(len(q.identities(self.c)),72)
        self.assertEqual(self.c['horizon'],50);self.assertEqual(self.agent.cfg.action_dim,2)
        self.assertEqual(self.agent.cfg.obs_shape,{'state':(10,)})
        self.assertFalse(set(self.c['adaptation_seeds']) & set(self.c['evaluation_seeds']))
        a=SimpleNamespace(family='M1',severity=2.,seed=53000003)
        self.assertEqual(len(q.identities(self.c,a)),1)
        a.seed=54000001
        with self.assertRaises(ValueError):q.identities(self.c,a)
    def test_leakage_and_bad_boundary_rejected(self):
        self.ad.identity['adaptation_seed']=self.c['evaluation_seeds'][0]
        with self.assertRaises(AssertionError):self.observe(1)
        self.ad.identity=self.i
        with self.assertRaises(AssertionError):
            self.ad.observe(torch.zeros(10),torch.zeros(2),torch.zeros(10),0.,False,True,0,0,.5,1.)



    def test_fresh_optimizers_match_validated_settings(self):
        for opt,lr in [(self.ad.dynamics_optimizer,.0001),(self.ad.q_optimizer,.0003)]:
            g=opt.param_groups[0];self.assertEqual(g['lr'],lr);self.assertEqual(g['betas'],(.9,.999))
            self.assertEqual(g['weight_decay'],0);self.assertEqual(g['eps'],1e-8)
            self.assertFalse(opt.state)

if __name__=='__main__':unittest.main()

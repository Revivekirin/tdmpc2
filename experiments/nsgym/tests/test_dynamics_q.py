"""Actual CPU WorldModel/math tests; synthetic data never count as CUDA evidence."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace, MethodType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/nsgym/scripts'))
sys.path.insert(0,str(ROOT/'tdmpc2'))
import torch
from common import math
from common.dynamics_q import DynamicsQAdapter, expected_updates
from common.stage3a import equal_state
from tdmpc2 import TDMPC2
import run_dynamics_q as runner


class LearningContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(12)
        self.config, _ = runner.configuration()
        self.identity = dict(parameter='bthigh_damping',severity=2.,adaptation_seed=42000001,
                             method='dynamics_q_118',schedule='fixed')
        self.agent = runner.cpu_agent()
        self.adapter = DynamicsQAdapter(self.agent,self.config,self.identity)

    def observe(self, n):
        for step in range(self.adapter.transitions,n):
            ep,t = divmod(step,1000)
            self.adapter.observe(torch.randn(17),torch.randn(6).tanh(),torch.randn(17),
                                 float(step%7),False,t==999,ep,t,12.,6.)

    def batch(self):
        self.observe(64)
        return list(self.adapter.replay)

    def test_real_distributional_loss_finite_and_support(self):
        dyn,q,logits,target = self.adapter.losses(self.batch())
        self.assertEqual(logits.shape,(5,64,101))
        self.assertTrue(torch.isfinite(target).all())
        self.assertTrue(torch.isfinite(dyn) and torch.isfinite(q))
        projected=math.two_hot(target,self.agent.cfg)
        self.assertEqual(projected.shape,(64,101))
        torch.testing.assert_close(projected.sum(-1),torch.ones(64))
        self.assertTrue(((projected>0).sum(-1)<=2).all())
        explicit=torch.stack([-(projected*head.log_softmax(-1)).sum(-1).mean() for head in logits]).mean()
        torch.testing.assert_close(q,explicit)

    def test_bellman_reward_discount_time_limit_and_true_terminal(self):
        b = self.batch()
        b[0]['terminated']=True
        b[1]['truncated']=True
        rewards=torch.tensor([[r['reward']] for r in b])
        terminals=torch.tensor([[r['terminated']] for r in b],dtype=torch.float32)
        # Known target scalar isolates reward/discount/terminal semantics while
        # still calling the repository's original _td_target implementation.
        original=self.agent.model.Q
        def q_value(z,a,task,return_type='min',target=False,**kw):
            if target:
                self.assertEqual(return_type,'min')
                return torch.full((len(z),1),4.)
            return original(z,a,task,return_type=return_type,target=target,**kw)
        with patch.object(self.agent.model,'Q',side_effect=q_value):
            _,_,_,target=self.adapter.losses(b)
        torch.testing.assert_close(target,rewards+.995*(1-terminals)*4)
        self.assertEqual(float(target[0]),float(rewards[0]))
        self.assertAlmostEqual(float(target[1]-rewards[1]),.995*4,places=5)
        b[2]['discount']=.5
        with self.assertRaises(AssertionError):self.adapter.losses(b)

    def test_original_target_uses_online_actor_and_two_random_target_heads(self):
        model=self.agent.model
        z=torch.zeros(8,16); action=torch.zeros(8,6)
        logits=torch.full((5,8,101),-100.)
        for head in range(5):logits[head,:,50+head]=100.
        torch.manual_seed(9);selected=torch.randperm(5)[:2]
        expected=math.two_hot_inv(logits[selected],self.agent.cfg).min(0).values
        with patch.object(model._target_Qs,'forward',return_value=logits):
            torch.manual_seed(9)
            actual=model.Q(z,action,None,target=True,return_type='min')
        torch.testing.assert_close(actual,expected)
        with patch.object(model,'pi',wraps=model.pi) as pi, patch.object(model,'Q',wraps=model.Q) as q:
            self.agent._td_target(z,torch.ones(8,1),torch.zeros(8,1),None)
            self.assertEqual(pi.call_count,1)
            self.assertTrue(q.call_args.kwargs['target'])
            self.assertEqual(q.call_args.kwargs['return_type'],'min')

    def test_gradient_groups_are_isolated(self):
        dyn,q,_,_=self.adapter.losses(self.batch())
        q.backward()
        self.assertTrue(any(p.grad is not None for p in self.adapter.q_params))
        self.assertTrue(all(p.grad is None for p in self.adapter.dynamics_params))
        self.adapter.q_optimizer.zero_grad(set_to_none=True)
        dyn.backward()
        self.assertTrue(any(p.grad is not None for p in self.adapter.dynamics_params))
        self.assertTrue(all(p.grad is None for p in self.adapter.q_params))
        self.adapter.assert_fixed()

    def test_target_exact_ema_and_frozen_optimizer_ownership(self):
        self.observe(74)
        before=deepcopy(self.agent.model._target_Qs_params.state_dict())
        self.observe(75)
        online=self.agent.model._detach_Qs_params.state_dict()
        for k,v in self.agent.model._target_Qs_params.state_dict().items():
            if isinstance(v,torch.Tensor):torch.testing.assert_close(v,before[k].lerp(online[k],.01))
        changed={r['component']:r['changed'] for r in self.adapter.parameter_audit()}
        self.assertEqual(changed,dict(encoder=False,dynamics=True,reward=False,q=True,target_q=True,actor=False))
        for opt,params in [(self.adapter.q_optimizer,self.adapter.q_params),
                           (self.adapter.dynamics_optimizer,self.adapter.dynamics_params)]:
            self.assertEqual({id(p) for g in opt.param_groups for p in g['params']},{id(p) for p in params})
            self.assertTrue(all(int(s['step'])==1 for s in opt.state.values()))

    def test_3000_transitions_have_118_plus_118_updates(self):
        events=[]
        for step in range(1,3001):
            self.observe(step)
            if self.adapter.last_metrics:events.append(step)
        self.assertEqual(events,list(range(75,3001,25)))
        self.assertEqual(self.adapter.dynamics_steps,118)
        self.assertEqual(self.adapter.q_steps,118)
        self.assertEqual(self.adapter.target_steps,118)
        self.assertEqual(len(self.adapter.replay),3000)
        self.assertEqual(expected_updates(64),0)
        self.assertEqual(expected_updates(75),1)
        with self.assertRaises(AssertionError):self.adapter.update()

    def test_no_future_or_reset_transition_leakage_and_replay_copy(self):
        x=torch.ones(17); n=torch.ones(17)*2
        self.adapter.observe(x,torch.zeros(6),n,5.,False,False,0,0,12.,6.)
        x.fill_(100);n.fill_(100)
        self.assertTrue(torch.equal(self.adapter.replay[0]['observation'],torch.ones(17)))
        self.assertTrue(torch.equal(self.adapter.replay[0]['next_observation'],torch.ones(17)*2))
        self.observe(75)
        self.assertLessEqual(max(self.adapter.last_sample_steps),75)
        self.assertEqual(len(set(self.adapter.last_sample_steps)),64)
        with self.assertRaises(AssertionError):
            self.adapter.observe(x,torch.zeros(6),n,5.,False,False,1,0,12.,6.)
        self.adapter.identity['adaptation_seed']=43000001
        with self.assertRaises(AssertionError):self.observe(76)

    def test_mpc_terminal_value_uses_original_scalar_decode(self):
        agent=self.agent
        agent.cfg.horizon=3;agent.cfg.num_samples=4
        agent._estimate_value=MethodType(TDMPC2._estimate_value,agent)
        logits=torch.full((5,4,101),-100.);logits[:,:,55]=100.
        with patch.object(agent.model._Qs,'forward',return_value=logits):
            result=agent._estimate_value(torch.zeros(4,16),torch.zeros(3,4,6),None)
        expected=torch.full((4,1),.995**3*(torch.exp(torch.tensor(1.)).item()-1))
        torch.testing.assert_close(result,expected,atol=1e-5,rtol=1e-5)

    def test_heldout_blocks_mutation_and_snapshot_roundtrip(self):
        self.observe(75)
        before=deepcopy(self.agent.model.state_dict())
        with self.adapter.held_out():
            with self.assertRaises(RuntimeError):self.adapter.update()
            with self.assertRaises(RuntimeError):self.observe(76)
            self.agent.model.Q(torch.zeros(1,16),torch.zeros(1,6),None)
        self.assertTrue(equal_state(before,self.agent.model.state_dict()))
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'snapshot.pt'
            torch.save(dict(model=before,adapter=self.adapter.state_dict()),p)
            saved=torch.load(p,weights_only=False)
            self.assertTrue(equal_state(saved['adapter'],self.adapter.state_dict()))
            fresh=runner.cpu_agent();fresh.model.load_state_dict(saved['model'])
            for a,b in zip(self.agent.model.parameters(),fresh.model.parameters()):torch.testing.assert_close(a,b)


class EvaluationContract(unittest.TestCase):

    def test_resume_only_preserves_pass_and_archives_partial(self):
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            p,skip=runner.destination(out,'stream')
            self.assertFalse(skip)
            (p/'partial').write_text('evidence')
            p,skip=runner.destination(out,'stream')
            self.assertFalse(skip)
            self.assertEqual(len(list(out.glob('interrupted-stream-*'))),1)
            runner.write(p/'completion.json',dict(status='PASS'))
            self.assertTrue(runner.destination(out,'stream')[1])




if __name__=='__main__':
    unittest.main()

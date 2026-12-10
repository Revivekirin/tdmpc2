"""Matched-policy reference, controlled identity and Q diagnostic checks."""

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

from research.dynamics_shift import tq_validation_reference as ref
from research.dynamics_shift import tq_validation_metrics as metrics
from research.dynamics_shift import final_b_evaluation as fb


class FakeEnvironment:
    def __init__(self,shift):
        self.shift=shift;self.step_count=0
    def reset(self,seed=None):
        self.step_count=0
        return np.array([0.],dtype=np.float32),{}
    def step(self,action):
        self.step_count+=1
        observation=np.array([self.step_count*.1],dtype=np.float32)
        return observation,float(self.step_count),False,self.step_count==5,{}
    def close(self):pass


class ValidationTests(unittest.TestCase):
    def test_replay_prefix_rejects_observation_or_reward_mismatch(self):
        bank=dict(observations=np.arange(6,dtype=np.float32).reshape(-1,1)*.1,
                  actions=np.zeros((5,1),dtype=np.float32),
                  rewards=np.arange(1,6,dtype=np.float32))
        self.assertAlmostEqual(float(ref.replay_prefix(FakeEnvironment(None),bank,5)[0]),.3)
        bad=dict(bank,rewards=bank["rewards"].copy());bad["rewards"][1]+=1
        with self.assertRaisesRegex(ValueError,"reward"):
            ref.replay_prefix(FakeEnvironment(None),bad,5)

    def test_same_terminal_state_copies_integration_and_checks_observation(self):
        class Model:
            nq=nv=na=nu=nbody=njnt=ngeom=1
        class Data:
            def __init__(self,value):
                self.qpos=np.array([value],dtype=np.float64)
                self.qvel=np.array([value+1],dtype=np.float64)
                self.time=3.
        class Raw:
            def __init__(self,value):
                self.model=Model();self.data=Data(value)
                self.np_random=np.random.default_rng(3)
            def _get_obs(self):return np.array([self.data.qpos[0],self.data.qvel[0]])
        class Env:
            def __init__(self,value):
                self.unwrapped=Raw(value);self._step=3;self.env=types.SimpleNamespace(t=3)
        fake=types.SimpleNamespace(
            mjtState=types.SimpleNamespace(mjSTATE_INTEGRATION=7),
            mj_stateSize=lambda model,sig:2,
            mj_getState=lambda model,data,state,sig:state.__setitem__(slice(None),
                                                [data.qpos[0],data.qvel[0]]),
            mj_setState=lambda model,data,state,sig:(data.qpos.__setitem__(0,state[0]),
                                                data.qvel.__setitem__(0,state[1])),
            mj_forward=lambda model,data:None)
        source,target=Env(2.),Env(9.)
        with patch.dict(sys.modules,{"mujoco":fake}):
            result=ref.same_terminal_state(source,target)
        self.assertEqual(result["state_compatibility"],"PASS")
        self.assertTrue(np.array_equal(source.unwrapped.data.qpos,target.unwrapped.data.qpos))

    def test_reference_repetitions_keep_first_action_and_common_state(self):
        bank=dict(observations=np.arange(6,dtype=np.float32).reshape(-1,1)*.1,
                  actions=np.zeros((5,1),dtype=np.float32),
                  rewards=np.arange(1,6,dtype=np.float32),
                  file="record.npz",bank_sha256="abc")
        def make(shift,seed):
            env=FakeEnvironment(shift)
            env.unwrapped=types.SimpleNamespace()
            env.env=types.SimpleNamespace(t=0)
            env._step=0
            env.getter=lambda raw:1.
            env.readback=lambda:1.5
            old_step=env.step
            def step(action):
                out=old_step(action);env._step=env.step_count;env.env.t=env.step_count
                return out
            env.step=step
            return env
        with patch.object(ref,"environment",side_effect=make), \
             patch.object(ref,"prior_action",return_value=np.zeros(1)), \
             patch.object(ref,"same_terminal_state",return_value={"state_compatibility":"PASS","state_sha256":"x"}):
            records=ref.generate_condition_reference(("torso_mass",1.5),bank,object(),43000001,
                                                     repetitions=2)
        self.assertEqual(len(records),2)
        self.assertEqual(records[0]["terminal_action"],records[1]["terminal_action"])
        self.assertEqual(records[0]["shifted"]["steps"],2)
        self.assertEqual(records[0]["nominal"]["steps"],2)

    def test_min_and_avg_use_same_two_decoded_q_heads(self):
        class Ensemble(torch.nn.Module):
            def forward(self,x):return torch.stack((x[:,0:1],2*x[:,0:1],4*x[:,0:1]))
        model=types.SimpleNamespace(_Qs=Ensemble(),_target_Qs=Ensemble())
        cfg=types.SimpleNamespace(num_q=3)
        z=torch.tensor([[2.]]);a=torch.tensor([[.1]])
        heads=torch.tensor([0,2])
        with patch("common.math.two_hot_inv",side_effect=lambda x,cfg:x):
            minimum=float(metrics.q_value(model,cfg,z,a,heads,aggregation="min"))
            average=float(metrics.q_value(model,cfg,z,a,heads,aggregation="avg"))
        self.assertEqual(minimum,2.)
        self.assertEqual(average,5.)

    def test_checkpoint_critic_and_bellman_rows_use_shared_reference(self):
        class Ensemble(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.heads=torch.nn.ModuleList([torch.nn.Linear(2,1) for _ in range(3)])
            def forward(self,x):return torch.stack([m(x) for m in self.heads])
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._encoder=torch.nn.Linear(1,1)
                self._pi=torch.nn.Linear(1,1)
                self._dynamics=torch.nn.Linear(2,1)
                self._Qs=Ensemble();self._target_Qs=Ensemble()
            def encode(self,observation,task):return self._encoder(observation)
            def next(self,z,a,task):return self._dynamics(torch.cat((z,a),-1))
        model=Model()
        for p in model.parameters():p.requires_grad_(False)
        agent=types.SimpleNamespace(model=model,device="cpu",cfg=types.SimpleNamespace(num_q=3))
        banks=[];refs=[]
        for offset in range(3):
            seed=43000001+offset
            observations=np.arange(6,dtype=np.float32).reshape(-1,1)*.1
            banks.append(dict(seed=seed,bank_sha256=f"hash{seed}",observations=observations,
                              actions=np.zeros((5,1),dtype=np.float32)))
            repeats=[dict(shifted=dict(return_sample=float(j),first_reward=.5,
                                        first_terminated=False,first_next_observation=[.4]))
                     for j in range(1,5)]
            refs.append(dict(bank_seed=seed,source_bank_sha256=f"hash{seed}",
                             terminal_observation=[.3],terminal_action=[0.],repetitions=repeats))
        cell=dict(run_id="f",checkpoint="unused",method="Frozen",shift=("torso_mass",1.5),
                  adaptation_seed=0)
        with patch.object(metrics,"load_agent",return_value=agent), \
             patch("research.dynamics_shift.tq_validation_metrics.tq.frozen_critic_check",return_value=True), \
             patch.object(metrics,"prior_action",return_value=np.array([0.])), \
             patch("common.math.two_hot_inv",side_effect=lambda x,cfg:x), \
             patch("common.math.soft_ce",side_effect=lambda pred,target,cfg:(pred-target).square()):
            result=metrics.evaluate_cell(cell,refs,banks,"unused",agent)
        self.assertEqual(len(result),3)
        self.assertTrue(all(abs(r["c_total_error"]-(r["a_dynamics_induced"]+
                             r["b_intrinsic_critic"]))<1e-7 for r in result))
        self.assertTrue(all(r["reference_repetitions"]==4 for r in result))

    def test_nominal_and_shifted_baseline_rows_share_schema(self):
        from evaluate_terminal_q_validation_a import critic_semantics,mpc_baseline_row,prior_baseline_row
        mpc=mpc_baseline_row(dict(bank_seed=1,q_reference=5,q_imagined=4,q_true_latent=4,
                                  a_dynamics_induced=0,b_intrinsic_critic=-1,c_total_terminal_q=-1),"nominal")
        prior=prior_baseline_row(dict(condition="nominal",bank_seed=1,reference_repetitions=4,
                                     reference_return_mean=5,reference_return_sd=1,
                                     q_imagined_min=4,q_true_latent_min=4,
                                     a_dynamics_induced=0,b_intrinsic_critic=-1,c_total_error=-1))
        self.assertEqual(tuple(mpc),tuple(prior))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"baseline.csv"
            fb.write_csv(path,[mpc,prior])
            self.assertEqual(len(metrics.read_csv(path)),2)
        text=critic_semantics(dict(planning_horizon=3,discount=.995,num_bins=101,
                                   num_q=5,entropy_coef=.0001),.01)
        self.assertIn("tau=0.01",text)
        self.assertIn("target-network bootstrap",text)

    def test_aggregate_keeps_frozen_and_matched_d_contrasts_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            cells=[]
            seed=42000001
            for method,seed,offset in (("Frozen",0,0),("D1-Adam",seed,1),
                                       ("DQ1-Adam",seed,2),("DH-Adam",seed,3),
                                       ("DQH-Adam",seed,4)):
                run_id=f"{method}-{seed}"
                cells.append(dict(run_id=run_id))
                rows=[]
                for bank_seed in (1,2,3):
                    rows.append(dict(run_id=run_id,method=method,
                        condition="torso_mass-k1.5",adaptation_seed=seed,bank_seed=bank_seed,
                        reference_repetitions=4,reference_return_mean=10.,
                        reference_return_mean_absolute=10.,q_output_displacement=offset,
                        a_dynamics_induced=offset,b_intrinsic_critic=offset,
                        c_total_error=offset,bellman_residual_current=offset,
                        bellman_residual_fixed_target=offset,
                        q_true_latent_min=10.+offset,td_target_current=10.,td_target_fixed=10.,
                        categorical_critic_loss_current_target=offset,
                        categorical_loss_semantics="test",current_target_q=offset,
                        fixed_frozen_target_q=offset))
                (root/f"{run_id}.json").write_text(json.dumps(dict(status="PASS",run_id=run_id,rows=rows)))
            counts=metrics.aggregate(root,cells,lambda output,cell:output/f"{cell['run_id']}.json",
                                     [],[],[])
            self.assertEqual(counts["paired_rows"],2)
            self.assertEqual(counts["frozen_pair_rows"],2)
            self.assertEqual(len(metrics.read_csv(root/"frozen_vs_dq_contrasts.csv")),2)

    def test_six_validation_figures_and_verdict_render(self):
        from research.dynamics_shift.tq_validation_figures import render
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            conditions=[f"{family}-k{ratio:g}" for family in ("bthigh_damping","torso_mass")
                        for ratio in (.5,.75,1.25,1.5,2.)]
            methods=("Frozen","D1-Adam","DH-Adam","DQ1-Adam","DQH-Adam")
            baseline=[];critic=[];summary=[];paired=[];controlled=[]
            for condition in ["nominal"]+conditions:
                for policy in ("frozen_closed_loop_MPC","frozen_stochastic_policy_prior"):
                    baseline.append(dict(condition=condition,reference_policy=policy,
                                         a_dynamics_induced=1,b_intrinsic_critic=2,c_total_error=3))
                for method in methods:
                    for seed in ((0,) if method=="Frozen" else (1,2,3)):
                        if condition=="nominal" and method!="Frozen":continue
                        for bank_seed in (43000001,43000002,43000003):
                            critic.append(dict(condition=condition,method=method,adaptation_seed=seed,
                                bank_seed=bank_seed,reference_return_mean=100,
                                q_true_latent_min=98))
                        summary.append(dict(condition=condition,method=method,adaptation_seed=seed,
                            true_latent_mae=2,imagined_latent_mae=3,bellman_current_mae=1,
                            bellman_fixed_mae=1.2))
            for condition in conditions:
                for seed in (1,2,3):
                    for method in ("D1-Adam","DH-Adam"):
                        paired.append(dict(condition=condition,adaptation_seed=seed,d_method=method,
                            true_latent_mae_dq_minus_d=-1,bellman_current_mae_dq_minus_d=.2))
                    for rep in range(4):
                        controlled.append(dict(condition=condition,bank_seed=seed,repetition=rep,
                            epsilon_nominal_signed=2,delta_q_shift=1,epsilon_shifted_signed=1,
                            identity_residual=0))
            fb.write_csv(root/"nominal_q_baseline.csv",baseline)
            fb.write_csv(root/"matched_policy_reference.csv",[dict(condition="nominal",bank_seed=1)])
            fb.write_csv(root/"controlled_dynamics_value_shift.csv",controlled)
            fb.write_csv(root/"critic_recovery.csv",critic)
            fb.write_csv(root/"critic_recovery_summary.csv",summary)
            fb.write_csv(root/"paired_critic_contrasts.csv",paired)
            figures=render(root)
            self.assertEqual(len(figures),6)
            self.assertTrue((root/"hypothesis_verdict.csv").exists())
            self.assertTrue(all(Path(r["svg"]).exists() for r in figures))


if __name__=="__main__":unittest.main()

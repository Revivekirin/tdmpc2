"""Terminal-Q identities, common reference and fixed-head aggregation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from research.dynamics_shift import final_b_evaluation as fb
from research.dynamics_shift import terminal_q_analysis as tq


class TerminalQTests(unittest.TestCase):
    def test_cell_preserves_model_and_shared_reference_identity(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._dynamics=torch.nn.Linear(2,1,bias=False)
                self._reward=torch.nn.Linear(2,1,bias=False)
                self._Qs=torch.nn.ModuleList([torch.nn.Linear(2,1,bias=False) for _ in range(3)])
            def encode(self,obs,task):return obs
            def next(self,z,a,task):return self._dynamics(torch.cat((z,a),-1))
            def reward(self,z,a,task):return self._reward(torch.cat((z,a),-1))
        # Ensemble forward has [Q, batch, bin] layout as in the real model.
        class Ensemble(torch.nn.Module):
            def __init__(self):
                super().__init__();self.heads=torch.nn.ModuleList([torch.nn.Linear(2,1) for _ in range(3)])
            def forward(self,x):return torch.stack([head(x) for head in self.heads])
        model=Model();model._Qs=Ensemble()
        for p in model.parameters():p.requires_grad_(False)
        before={k:v.detach().clone() for k,v in model.state_dict().items()}
        agent=type("Agent",(),dict(model=model,device="cpu",
                                    cfg=type("Config",(),dict(num_q=3))()))()
        banks=[];records=[]
        for i in range(20):
            banks.append(dict(observations=np.arange(8,dtype=np.float32).reshape(-1,1)*.1,
                              actions=np.zeros((7,1),dtype=np.float32),
                              rewards=np.arange(7,dtype=np.float32)*.1))
            records.append(dict(seed=43000001+i,sha256=f"sha{i}"))
        references=tq.make_reference(records,banks)
        cell=dict(checkpoint="unused",method="Frozen")
        with patch("research.dynamics_shift.terminal_q_analysis.load_agent",return_value=agent), \
             patch("research.dynamics_shift.terminal_q_analysis.frozen_critic_check",return_value=True), \
             patch("common.math.two_hot_inv",side_effect=lambda x,cfg:x):
            result=tq.evaluate_cell(cell,records,banks,references,"unused")
        self.assertEqual(len(result["rows"]),20)
        self.assertEqual(result["restoration_status"],"PASS")
        self.assertTrue(all(torch.equal(model.state_dict()[k],v) for k,v in before.items()))

    def test_reference_uses_actual_tail_and_fixed_terminal_action(self):
        rows=[dict(seed=43000001,sha256="bankhash")]
        bank=[dict(observations=np.arange(8,dtype=np.float32).reshape(-1,1),
                   actions=np.arange(7,dtype=np.float32).reshape(-1,1),
                   rewards=np.arange(1,8,dtype=np.float32))]
        refs=tq.make_reference(rows,bank,discount=.5,horizon=3)
        self.assertEqual(refs[0]["terminal_observation"],[3.])
        self.assertEqual(refs[0]["action_h"],[3.])
        self.assertAlmostEqual(refs[0]["actual_h3_reward_sum"],1+.5*2+.25*3)
        self.assertAlmostEqual(refs[0]["q_reference"],4+.5*5+.25*6+.125*7)
        self.assertEqual(refs[0]["reference_policy"],"frozen_closed_loop_MPC")

    def test_q_pair_uses_same_decoded_two_heads(self):
        class Q(torch.nn.Module):
            def forward(self,x):
                return torch.stack((x[:,0:1],2*x[:,0:1],3*x[:,0:1],4*x[:,0:1]))
        class Model:
            _Qs=Q()
        cfg=type("Config",(),{"num_q":4})()
        zhat=torch.tensor([[2.]])
        ztrue=torch.tensor([[1.]])
        action=torch.tensor([[.2]])
        with patch("common.math.two_hot_inv",side_effect=lambda x,cfg:x):
            imagined,true,heads=tq.q_pair(Model(),cfg,zhat,ztrue,action,seed=41)
        self.assertEqual(len(heads),2)
        self.assertEqual(len(set(heads)),2)
        self.assertAlmostEqual(imagined,2*true)

    def test_signed_and_square_identities_include_cancellation(self):
        r=tq.signed_decomposition(2.,4.,3.,1.5,1.,discount=.5,horizon=3)
        self.assertEqual((r["a_dynamics_induced"],r["b_intrinsic_critic"],r["c_total_terminal_q"]),(-2.,1.,-1.))
        self.assertEqual(r["interaction_2ab"],-4.)
        self.assertTrue(r["cancellation"])
        self.assertFalse(r["oracle_latent_worsens_squared_error"])
        self.assertAlmostEqual(r["signed_planning_score_error"],.5-.125)
        worse=tq.signed_decomposition(3.,2.,3.,0.,0.)
        self.assertTrue(worse["oracle_latent_worsens_squared_error"])
        self.assertTrue(worse["theoretical_worsening_condition"])

    def test_paired_aggregation_preserves_condition_and_adaptation_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            cells=[dict(run_id="f",experiment="frozen",method="Frozen",
                        shift=("torso_mass",1.5),adaptation_seed=0),
                   dict(run_id="d",experiment="e2-shifted",method="D1-Adam",
                        shift=("torso_mass",1.5),adaptation_seed=42),
                   dict(run_id="q",experiment="e2-shifted",method="DQ1-Adam",
                        shift=("torso_mass",1.5),adaptation_seed=42)]
            for c in cells:
                metric=tq.signed_decomposition(2.,1.,0.,3.,2.)
                result=dict(run_id=c["run_id"],restoration_status="PASS",
                            rows=[dict(bank_seed=43000001,bank_sha256="hash",q_imagined=2.,
                                       q_true_latent=1.,q_reference=0.,q_head_indices=[0,1],
                                       matched_h3_latent_mse=.1,**metric)])
                (root/f"{c['run_id']}.json").write_text(json.dumps(result))
            control=[]
            for method in ("Frozen","D1-Adam","DQ1-Adam"):
                control.append(dict(experiment="frozen" if method=="Frozen" else "e2-shifted",
                                    method=method,environment_steps=0 if method=="Frozen" else 10000,
                                    evaluation_environment=json.dumps(dict(mode="fixed",parameter="torso_mass",severity=1.5)),
                                    shift_parameter="torso_mass",shift_value=1.5,
                                    adaptation_seed=0 if method=="Frozen" else 42,episode_return=100))
            fb.write_csv(root/"control.csv",control)
            prediction=[]
            for c in cells:
                for seed in range(20):
                    prediction.append(dict(run_id=c["run_id"],horizon=3,
                                           window_count=10,mean_latent_mse=.1))
            fb.write_csv(root/"prediction_final.csv",prediction)
            counts=tq.aggregate(root,cells,lambda out,c:Path(out)/f"{c['run_id']}.json",
                                root/"control.csv",root)
            self.assertEqual(counts["paired_rows"],1)
            self.assertEqual(counts["integrated_rows"],3)
            self.assertEqual(len(tq.read_csv(root/"signed_error_decomposition.csv")),3)
            (root/"q.json").rename(root/"q.pending")
            partial=tq.aggregate(root,cells,lambda out,c:Path(out)/f"{c['run_id']}.json",
                                 root/"control.csv",root)
            self.assertEqual(partial["completed_cells"],2)
            self.assertEqual(partial["paired_rows"],0)

    def test_existing_bank_has_continuation_rewards(self):
        from research.dynamics_shift.final_c_value import load_bank
        directory=Path(__file__).resolve().parents[1]/"results/nsgym/analysis/p4a-migrate-20261208-v1/shifted-bank"
        if not directory.is_dir():self.skipTest("Migrated bank unavailable")
        rows=json.loads((directory/"dataset_index.json").read_text())
        records=[r for r in rows if r["condition"].get("parameter")=="bthigh_damping"
                 and float(r["condition"].get("severity"))==.5 and r["condition"].get("schedule")=="fixed"]
        self.assertEqual(len(records),20)
        data=[load_bank(directory,r) for r in records]
        reference=tq.make_reference(records,data)
        self.assertEqual(len(reference),20)
        self.assertTrue(all(r["continuation_steps"]==997 for r in reference))

    def test_nominal_planner_semantics_match_saved_config(self):
        nominal=Path(__file__).resolve().parents[1]/"results/nsgym/analysis/p4a-migrate-20261208-v1/nominal"
        if not nominal.is_dir():self.skipTest("Migrated nominal metadata unavailable")
        config=tq.audit_planner_config(nominal)
        self.assertEqual(config["planning_horizon"],3)
        self.assertEqual(config["discount"],.995)
        self.assertEqual(config["num_q"],5)
        self.assertIn("min of two",tq.semantics_text(config))

    def test_six_figures_render_from_complete_measured_schema(self):
        from research.dynamics_shift.terminal_q_figures import render
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            conditions=[f"{family}-k{severity:g}" for family in ("bthigh_damping","torso_mass")
                        for severity in (.5,.75,1.25,1.5,2.)]
            methods=("Frozen","D1-Adam","DH-Adam","DQ1-Adam","DQH-Adam")
            raw=[];integrated=[]
            for condition in conditions:
                for method in methods:
                    seeds=(0,) if method=="Frozen" else (1,2,3)
                    for seed in seeds:
                        run_id=f"{method}-{condition}-{seed}"
                        metric=tq.signed_decomposition(2.,1.,1.5,3.,2.)
                        raw.append(dict(run_id=run_id,method=method,condition=condition,
                                        adaptation_seed=seed,bank_seed=43000001,
                                        q_imagined=2.,q_reference=1.5,matched_h3_latent_mse=.1,**metric))
                        integrated.append(dict(run_id=run_id,method=method,condition=condition,
                                               adaptation_seed=seed,h3_latent_mse=.1,
                                               a_mae=1.,b_mae=.5,c_mae=.5,planning_mae=1.,
                                               heldout_return_mean=100.))
            fb.write_csv(root/"signed_error_decomposition.csv",raw)
            fb.write_csv(root/"integrated_prediction_q_control.csv",integrated)
            fb.write_csv(root/"paired_d_vs_dq_contrasts.csv",[
                dict(d_method=method,dq_method=method.replace("D1-","DQ1-").replace("DH-","DQH-"),
                     h3_latent_mse_dq_minus_d=0.,b_mae_dq_minus_d=0.,c_mae_dq_minus_d=0.,
                     planning_mae_dq_minus_d=0.,heldout_return_mean_dq_minus_d=0.)
                for method in ("D1-Adam","DH-Adam")])
            figures=render(root)
            self.assertEqual(len(figures),6)
            self.assertTrue(all(Path(r["pdf"]).is_file() for r in figures))


if __name__=="__main__":unittest.main()

"""Decision-relevant candidate and critic-only intervention correctness checks."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from research.dynamics_shift import tq_decision_core as core
from research.dynamics_shift import tq_validation_reference as ref
from research.dynamics_shift import final_b_evaluation as fb


class TestTerminalQDecision(unittest.TestCase):
    def test_control_row_uses_evaluator_seed_once(self):
        from evaluate_terminal_q_validation_b import control_record
        cell=dict(method="DQ1-Adam",adaptation_seed=42000001)
        result=dict(evaluation_seed=43000001,episode_return=12.,episode_length=1000)
        row=control_record(cell,"torso_mass-k1.5",43000001,"adapted_critic","sha",result)
        self.assertEqual(row["evaluation_seed"],43000001)
        self.assertEqual(row["episode_return"],12.)
        with self.assertRaisesRegex(ValueError,"different evaluation seed"):
            control_record(cell,"torso_mass-k1.5",43000002,"adapted_critic","sha",result)

    def test_common_candidate_set_is_deterministic_and_bounded(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.zeros(1))
            def encode(self,x,task):return x
            def next(self,z,a,task):return z
            def pi(self,z,task):return torch.ones(z.shape[0],2)*.2,{}
        agent=types.SimpleNamespace(model=Model(),device=torch.device("cpu"),
                                    cfg=types.SimpleNamespace(max_std=2.))
        bank=np.ones((3,2),dtype=np.float32)*.1
        a=core.candidate_actions(agent,np.zeros(2),bank,"torso_mass-k1.5",43000001)
        b=core.candidate_actions(agent,np.zeros(2),bank,"torso_mass-k1.5",43000001)
        self.assertEqual(len(a),8)
        self.assertTrue(all(np.array_equal(x,y) for x,y in zip(a,b)))
        self.assertTrue(np.array_equal(a[0],bank))
        self.assertTrue(all(np.max(abs(x))<=1 for x in a))

    def test_reused_part_a_candidate_keeps_reference_samples(self):
        class Env:
            def reset(self,seed):return np.zeros(2),{}
            def step(self,action):return np.ones(2)*.2,1.,False,False,{}
            def close(self):pass
        original=dict(terminal_observation=[.2,.2],terminal_action=[.1,.1],
            repetitions=[dict(terminal_action=[.1,.1],shifted=dict(return_sample=v))
                         for v in (2.,3.,4.,5.)])
        with patch.object(ref,"environment",return_value=Env()), \
             patch.object(core,"integration_state_hash",return_value="same-full-state"), \
             patch.object(core,"simulator_rng_hash",return_value="same-rng"):
            item=core.reference_candidate(("torso_mass",1.5),"torso_mass-k1.5",43000001,
                0,np.zeros((3,2)),object(),np.zeros(2),part_a=original,
                expected_reset_state_sha256="same-full-state",expected_rng_sha256="same-rng")
        self.assertEqual(item["reference_return_samples"],[2.,3.,4.,5.])
        self.assertTrue(item["part_a_reused"])
        self.assertEqual(item["reset_state_sha256"],"same-full-state")
        self.assertEqual(item["reset_rng_sha256"],"same-rng")
        self.assertAlmostEqual(item["actual_h3_reward_sum"],1+.995+.995**2)

    def test_critic_swap_changes_only_online_q_and_restores(self):
        class Model(torch.nn.Module):
            def __init__(self,q):
                super().__init__()
                self._dynamics=torch.nn.Linear(2,2)
                self._Qs=torch.nn.Linear(2,1)
                self._target_Qs=torch.nn.Linear(2,1)
                with torch.no_grad():self._Qs.weight.fill_(q)
        adapted=types.SimpleNamespace(model=Model(2.))
        nominal=types.SimpleNamespace(model=Model(1.))
        before={k:v.clone() for k,v in adapted.model.state_dict().items()}
        original,non_q=core.replace_planner_critic(adapted,nominal)
        self.assertTrue(torch.equal(adapted.model._Qs.weight,nominal.model._Qs.weight))
        self.assertTrue(torch.equal(adapted.model._target_Qs.weight,before["_target_Qs.weight"]))
        core.restore_planner_critic(adapted,original,non_q)
        self.assertTrue(all(torch.equal(v,adapted.model.state_dict()[k]) for k,v in before.items()))

    def test_centered_candidate_error_separates_offset_from_ranking(self):
        rows=[dict(condition="m",bank_seed=1,method="Frozen",adaptation_seed=0,
                   variant="original",candidate_id=i,predicted_score=i+100.,
                   reference_score=float(i),true_latent_q_error=0.,
                   imagined_terminal_q=float(i),reference_terminal_q=float(i))
              for i in range(8)]
        measured=core.candidate_metrics(rows)
        self.assertAlmostEqual(measured["absolute_score_mae"],100.)
        self.assertAlmostEqual(measured["centered_score_mae"],0.)
        self.assertAlmostEqual(measured["finite_candidate_regret"],0.)
        self.assertAlmostEqual(measured["spearman"],1.)
        self.assertAlmostEqual(measured["weight_total_variation"],0.)

    def test_aggregate_pairs_same_checkpoint_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            rows=[]
            for variant,offset in (("adapted_critic",0.),("nominal_critic",1.)):
                rows += [dict(condition="torso_mass-k1.5",bank_seed=43000001,
                    method="DQ1-Adam",adaptation_seed=42000001,variant=variant,
                    candidate_id=i,predicted_score=float(i+offset),reference_score=float(i),
                    true_latent_q_error=offset,imagined_terminal_q=float(i+offset),
                    reference_terminal_q=float(i)) for i in range(8)]
            path=output/"raw.json";path.write_text(json.dumps(dict(rows=rows)))
            _,measured,pairs=core.aggregate_candidates([path],output)
            self.assertEqual(len(measured),2)
            self.assertEqual(len(pairs),1)
            self.assertAlmostEqual(pairs[0]["delta_b_q"],-1.)
            self.assertEqual(len(fb.read_csv(output/"candidate_scores.csv")),16)

    def test_five_figures_and_four_verdicts_from_complete_schema(self):
        from research.dynamics_shift.tq_decision_figures import render
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);part_a=root/"part_a";part_a.mkdir()
            conditions=[f"{family}-k{ratio:g}" for family in ("bthigh_damping","torso_mass")
                        for ratio in (.5,.75,1.25,1.5,2.)]
            methods=("Frozen","D1-Adam","DH-Adam","DQ1-Adam","DQH-Adam")
            metric=[];scores=[];pairs=[];baseline=[];controlled=[];summary=[]
            for condition in conditions:
                for method in methods:
                    for seed in ((0,) if method=="Frozen" else (42000001,42000002,42000003)):
                        if method.startswith("DQ"):
                            summary.append(dict(method=method,condition=condition,
                                                true_latent_mae=5.))
                        for bank_seed in (43000001,43000002,43000003):
                            for variant in (("adapted_critic","nominal_critic") if method.startswith("DQ")
                                            else ("original",)):
                                metric.append(dict(method=method,condition=condition,
                                    adaptation_seed=seed,bank_seed=bank_seed,variant=variant,
                                    absolute_score_mae=4.,centered_score_mae=2.,
                                    pairwise_score_difference_mae=2.,spearman=.5,top_k_overlap=.5,
                                    finite_candidate_regret=1.,weight_total_variation=.2,
                                    true_latent_q_mae=3.))
                                scores.extend(dict(method=method,condition=condition,
                                    adaptation_seed=seed,bank_seed=bank_seed,variant=variant,
                                    candidate_id=i) for i in range(8))
                            if method.startswith("DQ"):
                                pairs.append(dict(method=method,condition=condition,
                                    adaptation_seed=seed,bank_seed=bank_seed,evaluation_seed=bank_seed,
                                    delta_j_q=float(seed%3)-1.,delta_b_q=.2,
                                    delta_regret_q=.1))
                for bank_seed in (43000001,43000002,43000003):
                    baseline.append(dict(condition=condition,
                        reference_policy="frozen_stochastic_policy_prior",b_intrinsic_critic=3.))
                    for rep in range(4):
                        controlled.append(dict(condition=condition,bank_seed=bank_seed,
                            repetition=rep,delta_q_shift=.5))
            baseline.extend(dict(condition="nominal",reference_policy="frozen_stochastic_policy_prior",
                                 b_intrinsic_critic=1.) for _ in range(3))
            fb.write_csv(root/"relative_error_metrics.csv",metric)
            fb.write_csv(root/"candidate_scores.csv",scores)
            fb.write_csv(root/"paired_intervention_contrasts.csv",pairs)
            fb.write_csv(part_a/"nominal_q_baseline.csv",baseline)
            fb.write_csv(part_a/"controlled_dynamics_value_shift.csv",controlled)
            fb.write_csv(part_a/"critic_recovery_summary.csv",summary)
            figures=render(root,part_a)
            self.assertEqual(len(figures),5)
            self.assertEqual(len(fb.read_csv(root/"final_hypothesis_verdict.csv")),4)
            self.assertTrue(all((root/"figures"/(r["figure"]+".svg")).is_file() for r in figures))


if __name__=="__main__":unittest.main()

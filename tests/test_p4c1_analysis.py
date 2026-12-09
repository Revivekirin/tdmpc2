"""Small correctness checks for P4C-1 seed and bound handling."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift import p4c1_analysis as a


class P4C1Test(unittest.TestCase):
    def test_condition_token_only_decodes_number(self):
        self.assertEqual(a.condition_token("bthigh_damping-k0p5"), "bthigh_damping-k0.5")
        self.assertEqual(a.condition_token("torso_mass-k1p5"), "torso_mass-k1.5")

    def test_control_evaluation_seeds_are_averaged_before_adaptation(self):
        rows=[]
        for method, seed, values in (("Frozen",0,[10,20]),("D1-Adam",1,[12,24]),("D1-Adam",2,[8,26])):
            for eval_seed,value in enumerate(values):
                rows.append(dict(experiment="frozen" if method=="Frozen" else "e2-shifted",
                                 comparison_group="x",method=method,adaptation_seed=str(seed),
                                 environment_steps="0" if method=="Frozen" else "10000",
                                 evaluation_environment=json.dumps({"mode":"fixed","parameter":"torso_mass","severity":1.5}),
                                 evaluation_seed=str(eval_seed),snapshot_sha256=method+str(seed),
                                 shift_parameter="torso_mass",shift_value="1.5",radius="0",
                                 episode_return=str(value)))
        aggregated,_=a.aggregate_control(rows)
        adapted=[x for x in aggregated if x["method"]=="D1-Adam"]
        self.assertEqual(len(adapted),2)
        self.assertEqual(sorted(x["frozen_relative_improvement"] for x in adapted),[2,3])
        self.assertTrue(all(x["evaluation_seed_count"]==2 for x in adapted))

    def test_geometry_negative_s0_is_preserved(self):
        row=dict(baseline_gradient_norm_squared="2",zeroth_order_sharpness_estimate="-0.5",
                 first_order_sharpness_estimate="3",max_positive_hessian_eigenvalue="4",
                 max_eigen_residual_estimate="1",radius="0.01",method="D1-SAM")
        actual=a.make_geometry([row])[0]
        self.assertTrue(actual["negative_s0"])
        self.assertEqual(actual["zeroth_order_sharpness_estimate"],"-0.5")
        self.assertEqual(actual["hessian_relative_residual"],1/4.000000000001)

    def test_horizon_pair_requires_same_bank_hash(self):
        base=dict(training_condition="torso_mass-k1.5",bank_condition="torso_mass-k1.5",
                  adaptation_seed="1",environment_steps="10000",horizon="3",rollout_mse=1,
                  teacher_forced_mse=1,snapshot_sha256="a",method="D1-Adam",bank_sha256="bank1")
        second=dict(base,method="D1-SAM",bank_sha256="bank2",rollout_mse=2)
        _,pairs=a.make_horizon_tables([base,second])
        self.assertEqual(pairs,[])

    def test_bound_uses_saved_slack_and_violation(self):
        row=dict(job_id="job",method="D1-Adam",adaptation_seed="1",environment_steps="10000",
                 training_condition="torso_mass-k1.5",bank_condition="torso_mass-k1.5",
                 snapshot_sha256="model",bank_sha256="bank",bank_seed="1",horizon="3",start="0",
                 teacher_forced_l2="0.2",teacher_forced_mse="0.04",rollout_error_l2="2",
                 rollout_mse="4",dynamics_induced_l2="1.8",previous_error_l2="1",
                 empirical_secant_gain="1.8",triangle_slack="0",sampled_k_bound_slack="-0.5",
                 sampled_k_bound_violated="True")
        _,bounds,_=a.make_propagation([row],[],[],[])
        self.assertEqual(bounds[0]["sampled_jacobian_estimated_bound_l2"],1.5)
        self.assertEqual(bounds[0]["sampled_bound_violations"],1)

    def test_d1_environment_steps_and_training_monitor_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/"runs/e2-shifted/D1-Adam/torso_mass-k1p5/r0-seed1/child"
            run.mkdir(parents=True)
            (run/"manifest.json").write_text(json.dumps({"source_dirty":False,"source_revision":"rev"}))
            (run/"environment_steps.jsonl").write_text(json.dumps({"adaptation_steps":100,"reward":1,"episode_return_so_far":2,"gradient_updates":3})+"\n")
            (run/"optimizer_updates.jsonl").write_text(json.dumps({"environment_step":100,"dynamics_optimizer_step":3,"backward_count":1,"valid_real_transitions":64})+"\n")
            (run/"training_prediction.csv").write_text("subset,environment_steps,optimizer_steps,method,horizon,bank_label,mean_latent_mse\nmonitor,100,3,D1-Adam,1,shifted,0.1\n")
            env,updates,coverage,monitor=a.make_training([tmp])
            self.assertEqual(env[0]["environment_steps"],100)
            self.assertEqual(env[0]["training_condition"],"torso_mass-k1.5")
            self.assertEqual(coverage[0]["prediction_monitor_records"],1)
            self.assertEqual(monitor[0]["mean_latent_mse"],"0.1")


if __name__ == "__main__":
    unittest.main()

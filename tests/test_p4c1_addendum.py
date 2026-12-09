import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tdmpc2"))
from research.dynamics_shift import p4c1_addendum as a


class P4C1AddendumTest(unittest.TestCase):
    def test_rank_correlation_and_condition_centering(self):
        rows=[]
        for cond,offset in (("torso_mass-k1.5",0),("bthigh_damping-k0.5",100)):
            for seed in range(3):
                rows.append(dict(training_condition=cond,adaptation_seed=str(seed),method=f"M{seed}",
                                 snapshot_sha256=f"{cond}{seed}",bank_sha256=cond,
                                 environment_steps="10000",hessian=offset+seed,
                                 return_mean=offset-seed,input_jacobian=offset+seed,
                                 **{f"h{h}_mse":offset+seed for h in a.HORIZONS}))
        correlations=a.conditional_correlations(rows,[])
        pooled=next(r for r in correlations if r["metric"]=="hessian" and r["scope"]=="pooled")
        centered=next(r for r in correlations if r["metric"]=="hessian" and r["scope"]=="condition_centered")
        self.assertGreater(pooled["pearson"],0)
        self.assertAlmostEqual(centered["pearson"],-1)

    def test_error_alignment_window_level_and_zero_denominator(self):
        common=dict(job_id="j",snapshot_sha256="s",bank_sha256="b",method="D1-Adam",
                    training_condition="torso_mass-k1.5",bank_condition="torso_mass-k1.5",
                    adaptation_seed="1",environment_steps="10000",horizon="3",start="0")
        valid=a.error_alignment([dict(common,rollout_error_l2="5",teacher_forced_l2="3",dynamics_induced_l2="4")])[0]
        self.assertAlmostEqual(valid["alignment_cosine"],0)
        self.assertAlmostEqual(valid["cancellation_ratio"],1-5/7)
        zero=a.error_alignment([dict(common,rollout_error_l2="3",teacher_forced_l2="3",dynamics_induced_l2="0")])[0]
        self.assertIsNone(zero["alignment_cosine"])
        self.assertTrue(zero["zero_alignment_denominator"])

    def test_path_length_is_sum_of_observed_update_norms(self):
        common=dict(run_id="r",experiment="e2-shifted",method="D1-Adam",training_condition="torso_mass-k1.5",
                    adaptation_seed="1",source_revision="rev",q_optimizer_steps="0",dynamics_raw_gradient_norm="1",
                    dynamics_postclip_gradient_norm="1",sam_gradient_cosine="",q_raw_gradient_norm="",
                    q_parameter_update_norm="",backward_count="1",optimizer_runtime_seconds="1",
                    q_optimizer_runtime_seconds="",cumulative_optimizer_runtime_seconds="1")
        rows=[dict(common,environment_steps="75",dynamics_optimizer_steps="1",dynamics_parameter_update_norm="3",
                   dynamics_displacement_from_initial="3",cumulative_backward_count="1"),
              dict(common,environment_steps="100",dynamics_optimizer_steps="2",dynamics_parameter_update_norm="4",
                   dynamics_displacement_from_initial="5",cumulative_backward_count="2")]
        actual=a.optimization_paths(rows)
        self.assertEqual(actual[-1]["dynamics_cumulative_path_length"],7)
        self.assertAlmostEqual(actual[-1]["dynamics_displacement_over_path"],5/7)


if __name__=="__main__":unittest.main()

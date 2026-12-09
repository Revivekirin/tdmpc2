import sys
import importlib.util
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tdmpc2"))
from research.dynamics_shift import directional_second_order as d


class DirectionalSecondOrderTest(unittest.TestCase):
    def test_summary_uses_pair_level_errors(self):
        rows=[]
        for actual,first,second,integrated in ((1,0,1,1),(2,1,2,2),(3,2,3,3)):
            rows.append(dict(training_condition="torso_mass-k1.5",bank_condition="nominal",method="D1-Adam",
                             actual_loss_change=actual,first_order_prediction=first,
                             second_order_prediction=second,integrated_prediction=integrated))
        summary=d.approximation_summary(rows)
        first=next(x for x in summary if x["approximation"]=="first_order")
        second=next(x for x in summary if x["approximation"]=="second_order")
        self.assertEqual(first["mae"],1)
        self.assertEqual(second["rmse"],0)
        self.assertEqual(second["r2"],1)

    def test_nominal_sign_reversal_is_reported_without_return_claim(self):
        rows=[dict(bank_condition="nominal",first_order_term=-1,actual_loss_change=2,
                   second_order_prediction=1,integrated_prediction=2,second_order_residual=1)]
        selected=d.nominal_mismatch(rows)
        self.assertEqual(len(selected),1)
        self.assertTrue(selected[0]["second_order_predicts_increase"])

    def test_enrichment_requires_exact_bank_and_successor(self):
        row=dict(to_step=10000,from_step=5000,to_sha256="next",from_sha256="previous",
                 bank_sha256="bank",bank_condition="torso_mass-k1.5",adaptation_seed=1)
        geom=[dict(snapshot_sha256="next",bank_sha256="bank",radius="0.01",max_positive_hessian_eigenvalue="0.2")]
        ctl=[dict(snapshot_sha256="previous",evaluation_condition="torso_mass-k1.5",adaptation_seed="1",mean_return="5"),
             dict(snapshot_sha256="next",evaluation_condition="torso_mass-k1.5",adaptation_seed="1",mean_return="7")]
        actual=d.enrich([row],geom,ctl)[0]
        self.assertEqual(actual["successor_max_positive_eigenvalue"],0.2)
        self.assertEqual(actual["heldout_return_change"],2)
        self.assertEqual(actual["eigenvalue_checkpoint_role"],"successor_10k")

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch unavailable locally")
    def test_hvp_quadratic_matches_actual_directional_change(self):
        import torch
        from research.dynamics_shift.geometry_metrics import gradient,hvp,temporary_perturbation
        theta=torch.nn.Parameter(torch.tensor([1.0,2.0],dtype=torch.float64))
        matrix=torch.diag(torch.tensor([2.0,4.0],dtype=torch.float64))
        u=torch.tensor([0.2,-0.1],dtype=torch.float64)
        loss=lambda:0.5*theta@matrix@theta
        before=float(loss().detach())
        a=float(gradient(loss,[theta])@u)
        q0=float(u@hvp(loss,[theta],u))
        with temporary_perturbation([theta],u):
            after=float(loss().detach())
        self.assertAlmostEqual(after-before,a+0.5*q0,places=12)


if __name__=="__main__":unittest.main()

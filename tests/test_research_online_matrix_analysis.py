"""Deterministic numerical checks; never opens a simulator or model."""
import math
import runpy
import unittest
from pathlib import Path

M = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                       "tdmpc2/research/dynamics_shift/reporting/online_matrix.py"))


class OnlineMatrixAnalysisTests(unittest.TestCase):
    def test_objective_cells(self):
        self.assertEqual(len(set(M["CELLS"].values())), 4)
        for cell, (dynamics, critic) in M["CELLS"].items():
            self.assertTrue(M["cell_objectives"](cell, dict(dynamics_objective=dynamics,
                                                           critic_objective=critic,
                                                           q_gradient_input="detached_actual_encoding")))
        self.assertFalse(M["cell_objectives"]("B", dict(dynamics_objective="wrong",
                                                       critic_objective="imagined_multi_position_critic")))

    def test_factorial_formulas_and_signs(self):
        values={"A":1,"B":3,"C":5,"D":11}
        weights=M["CONTRASTS"]
        effect=lambda name: sum(values[cell]*w for cell,w in weights[name].items())
        self.assertEqual(effect("B-A"),2)
        self.assertEqual(effect("C-A"),4)
        self.assertEqual(effect("D-A"),10)
        self.assertEqual(effect("dynamics"),6)
        self.assertEqual(effect("critic_regime"),4)
        self.assertEqual(effect("interaction"),4)

    def test_evaluation_seeds_are_nested_in_stream(self):
        rows=[]
        for cell,value in (("A",1),("B",3),("C",5),("D",11)):
            for adapt_seed in (1,2,3):
                for eval_seed in range(5):
                    rows.append(dict(task="t",shift_family="f",severity=2.,objective_cell=cell,
                                     adaptation_seed=adapt_seed,evaluation_kind="shifted",
                                     evaluation_seed=eval_seed,episode_return=value+adapt_seed+eval_seed))
        streams=M["stream_means"](rows,"episode_return")
        self.assertEqual(len(streams),12)
        self.assertTrue(all(s["evaluation_seed_count"]==5 for s in streams))
        summary=M["summarize"](streams)
        self.assertEqual(len(summary),4)
        self.assertTrue(all(s["adaptation_streams"]==3 for s in summary))
        effects=M["contrasts"](streams)
        self.assertEqual(len(effects),3*len(M["CONTRASTS"]))
        self.assertEqual({e["effect"] for e in effects if e["contrast"]=="interaction"},{4})

    def test_missing_cell_rejected(self):
        rows=[dict(task="t",shift_family="f",severity=2.,objective_cell=cell,
                   adaptation_seed=1,evaluation_kind="shifted",prediction_horizon="",
                   mean_value=1.,evaluation_seed_count=5,within_stream_sd=0.)
              for cell in "ABC"]
        with self.assertRaisesRegex(ValueError,"Unpaired"):
            M["contrasts"](rows)

    def test_nonfinite_rejected(self):
        for value in (float("nan"),float("inf"),"-inf"):
            with self.assertRaisesRegex(ValueError,"Nonfinite"):
                M["number"](value,"test")

    def test_prediction_horizons_not_independent_streams(self):
        rows=[]
        for h in (1,2,3):
            for e in (10,11):
                rows.append(dict(task="t",shift_family="f",severity=1.,objective_cell="A",
                                 adaptation_seed=1,evaluation_kind="prediction",prediction_horizon=h,
                                 evaluation_seed=e,mse=h/100))
        streams=M["stream_means"](rows,"mse")
        self.assertEqual(len(streams),3)
        self.assertEqual([s["mean_value"] for s in streams],[.01,.02,.03])

    def test_bootstrap_resamples_adaptation_streams_with_fixed_seed(self):
        interval=M["bootstrap_interval"]([1.,2.,9.],seed=17,draws=200)
        self.assertEqual(interval,M["bootstrap_interval"]([1.,2.,9.],seed=17,draws=200))
        self.assertGreaterEqual(interval[0],1.)
        self.assertLessEqual(interval[1],9.)

    def test_duplicate_and_conflicting_canonical_keys_rejected(self):
        base=dict(task="t",objective_cell="A",evaluation_seed=1,episode_return=2.)
        for second in (dict(base),dict(base,episode_return=99.)):
            with self.assertRaisesRegex(ValueError,"Duplicate canonical key"):
                M["verify_unique_keys"]([base,second],("task","objective_cell","evaluation_seed"))

    def test_missing_or_duplicate_evaluation_seed_rejected(self):
        M["verify_seed_coverage"]([3,1,2],(1,2,3),"fixture")
        for seeds in ([1,2],[1,2,2]):
            with self.assertRaisesRegex(ValueError,"coverage/duplicate"):
                M["verify_seed_coverage"](seeds,(1,2,3),"fixture")


if __name__ == "__main__":
    unittest.main()

"""Correctness checks for read-only Final-B geometry and fixed-bank selection."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from research.dynamics_shift.final_b_evaluation import (
    ascent_direction, evaluate_cell, geometry_indices, paired_contrasts,
    radius_return_context, write_csv)
from research.dynamics_shift.geometry_metrics import lanczos_top_eigenpair


class FinalBGeometryTests(unittest.TestCase):
    def test_lanczos_maximum_algebraic_with_residual(self):
        vector=torch.nn.Parameter(torch.tensor([0.3,-0.2,0.1],dtype=torch.float64))
        matrix=torch.diag(torch.tensor([-4.0,1.0,3.0],dtype=torch.float64))
        loss=lambda: 0.5*vector@matrix@vector
        estimate,direction=lanczos_top_eigenpair(loss,[vector],iterations=3,seed=6,
                                                   relative_tolerance=1e-10)
        self.assertAlmostEqual(estimate["maximum_algebraic_eigenvalue"],3.0,places=8)
        self.assertLess(estimate["relative_residual"],1e-8)
        self.assertAlmostEqual(abs(float(direction[2])),1.0,places=7)

    def test_s1_ascent_restores_original_parameter(self):
        vector=torch.nn.Parameter(torch.tensor([0.3,-0.2],dtype=torch.float64))
        original=vector.detach().clone()
        loss=lambda: (vector.square()*torch.tensor([1.0,4.0],dtype=torch.float64)).sum()
        base=float((torch.autograd.grad(loss(),[vector])[0]).square().sum())
        direction=ascent_direction(loss,[vector],radius=0.01,steps=5,
                                    target="gradient_norm_squared")
        self.assertTrue(torch.equal(vector.detach(),original))
        self.assertAlmostEqual(float(direction.norm()),1.0,places=7)
        with torch.no_grad():vector.add_(0.01*direction)
        changed=float((torch.autograd.grad(loss(),[vector])[0]).square().sum())
        self.assertGreater(changed,base)

    def test_geometry_indices_use_all_20_trajectories(self):
        banks=[{"actions":[0]*1000} for _ in range(20)]
        indices=geometry_indices(banks,64)
        self.assertEqual(len(indices),64)
        self.assertEqual(len(set(indices)),64)
        self.assertEqual({bank for bank,_ in indices},set(range(20)))

    def test_paired_contrast_requires_matched_seed_and_radius(self):
        shared=dict(training_condition="torso_mass-k1.5",adaptation_seed=42,
                    radius=0.01,experiment="e2-shifted",
                    base_h1_mse=0.1,gradient_l2=1.0,
                    maximum_algebraic_eigenvalue=2.0,maximum_positive_eigenvalue=2.0)
        geometry=[dict(shared,method="D1-Adam",run_id="adam",s0_estimate=0.2,s1_estimate=1.0),
                  dict(shared,method="D1-SAM",run_id="sam",s0_estimate=0.1,s1_estimate=0.8)]
        prediction=[dict(run_id="adam",horizon=3,mean_latent_mse=0.3,window_count=10),
                    dict(run_id="sam",horizon=3,mean_latent_mse=0.2,window_count=10)]
        pair=paired_contrasts(prediction,geometry)
        self.assertEqual(len(pair),1)
        self.assertAlmostEqual(pair[0]["s1_estimate_sam_minus_adam"],-0.2)
        self.assertAlmostEqual(pair[0]["h3_mse_sam_minus_adam"],-0.1)

    def test_full_cell_preserves_model_and_bank_coverage(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._dynamics=torch.nn.Linear(3,2)

            def encode(self,observations,task):
                return observations[:,:2]

            def next(self,z,a,task):
                return self._dynamics(torch.cat((z,a),dim=-1))

        model=Model()
        for parameter in model.parameters():parameter.requires_grad_(False)
        agent=type("Agent",(),{"model":model,"device":"cpu"})()
        original={key:value.detach().clone() for key,value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            nominal=Path(directory)
            torch.save({"model":original},nominal/"model.pt")
            rows=[];banks=[]
            for index in range(20):
                rows.append(dict(seed=index+100,sha256=str(index),file=f"bank-{index}"))
                observations=torch.stack((torch.linspace(0,1,11),torch.linspace(1,0,11)),dim=1).numpy()
                banks.append(dict(observations=observations,actions=torch.zeros(10,1).numpy()))
            cell=dict(checkpoint=nominal/"model.pt")
            with patch("research.dynamics_shift.checkpoint_control_runner.load_agent",return_value=agent):
                result=evaluate_cell(cell,rows,banks,nominal,
                                     radii=(0.001,),alphas=(-0.01,0,0.01),
                                     geometry_count=64,lanczos_iterations=3,
                                     search_directions=1,ascent_steps=1,prediction_stride=3)
            self.assertEqual(len(result["prediction"]),40)
            self.assertEqual(len(result["geometry_indices"]),64)
            self.assertEqual(result["restoration_status"],"PASS")
            self.assertFalse(result["geometry"][0]["negative_s0"])
            self.assertFalse(result["geometry"][0]["s1_below_base"])
            self.assertTrue(all(torch.equal(model.state_dict()[key],value)
                                for key,value in original.items()))

    def test_e4_return_method_label_normalizes_radius_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"control.csv"
            write_csv(path,[dict(experiment="e4-sam-radius",method="D1-SAM-r0.001",
                                 environment_steps="10000",shift_parameter="torso_mass",
                                 shift_value="1.5",radius="0.001",adaptation_seed="42000001",
                                 evaluation_environment='{"mode":"fixed","parameter":"torso_mass","severity":1.5}',
                                 evaluation_seed="43000001",episode_return="1000")])
            rows=radius_return_context(path)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["method"],"D1-SAM")


if __name__=="__main__":
    unittest.main()

"""Finite-horizon matched-action value and parameter restoration checks."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from research.dynamics_shift import final_b_evaluation as fb
from research.dynamics_shift import final_c_value as fc


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._dynamics=torch.nn.Linear(2,1,bias=False)
        self._reward=torch.nn.Linear(2,1,bias=False)
        with torch.no_grad():
            self._dynamics.weight.copy_(torch.tensor([[1.,1.]]))
            self._reward.weight.copy_(torch.tensor([[1.,0.]]))

    def encode(self,observation,task):
        return observation

    def next(self,z,action,task):
        return self._dynamics(torch.cat((z,action),-1))

    def reward(self,z,action,task):
        return self._reward(torch.cat((z,action),-1))


class FinalCValueTests(unittest.TestCase):
    def setUp(self):
        self.model=ToyModel()
        self.banks=[];self.bank_rows=[]
        for index in range(20):
            action=np.full((10,1),0.1,dtype=np.float32)
            observation=np.arange(11,dtype=np.float32).reshape(-1,1)*0.1+index*0.001
            reward=observation[:-1,0].copy()
            self.banks.append(dict(observations=observation,actions=action,rewards=reward))
            self.bank_rows.append(dict(seed=index+10,sha256=f"sha{index}"))

    def test_h3_value_uses_matched_recorded_rewards(self):
        with patch("common.math.two_hot_inv",side_effect=lambda x,cfg:x):
            rows=fc.fixed_action_values(self.model,None,self.banks[:1],discount=0.5,stride=3)
        starts,predicted,actual=rows[0]
        self.assertEqual(starts,[0,3,6])
        self.assertTrue(np.allclose(predicted,actual,atol=1e-7))
        self.banks[0]["rewards"][0]+=1
        with patch("common.math.two_hot_inv",side_effect=lambda x,cfg:x):
            _,same_prediction,changed_actual=fc.fixed_action_values(self.model,None,self.banks[:1],discount=0.5,stride=3)[0]
        self.assertTrue(np.array_equal(predicted,same_prediction))
        self.assertAlmostEqual(changed_actual[0]-actual[0],1.0)

    def test_direction_reproduces_final_b_saved_profile_and_restores(self):
        indices=fb.geometry_indices(self.banks,64)
        fake=dict(restoration_status="PASS",
                  geometry_indices=[dict(bank_seed=self.bank_rows[b]["seed"],
                                         bank_sha256=self.bank_rows[b]["sha256"],step=s) for b,s in indices])
        agent=type("Agent",(),dict(model=self.model,device="cpu",cfg=None))()
        params=list(self.model._dynamics.parameters())
        loss=fc._geometry_loss(agent,self.banks,indices)
        for p in params:p.requires_grad_(True)
        base=float(loss().detach())
        random=fc.random_direction(params,self.bank_rows[0]["seed"])
        maximizer=fb.ascent_direction(loss,params,0.01,steps=6,target="loss")
        fake["loss_profiles"]=[]
        for name,direction in (("random_0",random),("loss_maximizing",maximizer)):
            with fc.temporary_perturbation(params,0.01*direction):
                increase=float(loss().detach())-base
            fake["loss_profiles"].append(dict(direction=name,alpha=0.01,loss_increase=increase))
        for p in params:p.requires_grad_(False)
        original={k:v.detach().clone() for k,v in self.model.state_dict().items()}
        rebuilt,base_loss=fc.direction_from_final_b(agent,self.banks,self.bank_rows,fake)
        self.assertAlmostEqual(base_loss,base)
        self.assertEqual(set(rebuilt),set(fc.DIRECTIONS))
        self.assertTrue(all(torch.equal(self.model.state_dict()[k],v) for k,v in original.items()))
        fake["loss_profiles"][0]["loss_increase"]+=0.1
        with self.assertRaisesRegex(ValueError,"mismatch"):
            fc.direction_from_final_b(agent,self.banks,self.bank_rows,fake)

    def test_radius_zero_is_exact_baseline_and_model_restored(self):
        agent=type("Agent",(),dict(model=self.model,device="cpu",cfg=None))()
        before={k:v.detach().clone() for k,v in self.model.state_dict().items()}
        with patch("research.dynamics_shift.final_c_value.load_agent",return_value=agent), \
             patch("research.dynamics_shift.final_c_value.direction_from_final_b",
                   return_value=({"random_0":torch.nn.utils.parameters_to_vector(self.model._dynamics.parameters()).detach()*0+1.,
                                  "loss_maximizing":torch.nn.utils.parameters_to_vector(self.model._dynamics.parameters()).detach()*0+1.},0.0)), \
             patch("common.math.two_hot_inv",side_effect=lambda x,cfg:x):
            cell=dict(checkpoint="unused")
            raw=dict(geometry_indices=[dict(bank_sha256=r["sha256"],step=0) for r in self.bank_rows[:1]],
                     loss_profiles=[dict(direction=d,alpha=0.01,loss_increase=0.) for d in fc.DIRECTIONS])
            result=fc.evaluate_cell(cell,self.bank_rows,self.banks,"unused",raw,discount=0.5)
        zeros=[r for r in result["rows"] if r["evaluation_radius"]==0]
        self.assertEqual(len(zeros),40)
        self.assertTrue(all(r["value_gap_increase"]==0 for r in zeros))
        self.assertTrue(all(torch.equal(self.model.state_dict()[k],v) for k,v in before.items()))

    def test_four_vector_figures_render_without_dense_cross_scatter(self):
        from research.dynamics_shift.final_c_value_figures import render
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows=[];pairs=[]
            for method in fb.METHODS:
                for direction in fc.DIRECTIONS:
                    for radius in fc.RADII:
                        rows.append(dict(experiment="e2-shifted",method=method,direction=direction,
                                         evaluation_radius=radius,training_condition="torso_mass-k1.5",
                                         adaptation_seed=42000001,prediction_loss_increase=radius,
                                         perturbed_model_value_mae=1+radius,value_gap_increase=radius))
                        if method.endswith("-Adam"):
                            pairs.append(dict(objective=method.split("-")[0],condition="torso_mass-k1.5",
                                              direction=direction,evaluation_radius=radius,adaptation_seed=42000001,
                                              value_mae_sam_minus_adam=0.1,
                                              value_gap_increase_sam_minus_adam=0.02))
            fb.write_csv(root/"value_robustness.csv",rows)
            fb.write_csv(root/"paired_value_robustness.csv",pairs)
            figures=render(root)
            self.assertEqual(len(figures),4)
            self.assertTrue(all((root/"figures"/(name+".svg")).is_file() for name in figures))


if __name__=="__main__":unittest.main()

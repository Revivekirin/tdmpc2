"""Small CPU fixtures for predictor differential and update geometry."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.checkpoints import file_sha256  # noqa: E402
from research.dynamics_shift.gradient_curvature import ParameterLayout, gradient, hvp, lanczos_extremes  # noqa: E402
from research.dynamics_shift.paired_bank import load_paired_bank, validate_arrays  # noqa: E402
from research.dynamics_shift.update_geometry import encoded_batch, fresh_adam, one_step, prepare_predictor  # noqa: E402


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._encoder = torch.nn.Linear(2, 2, bias=False)
        self._dynamics = torch.nn.Linear(3, 2)
        self._reward = torch.nn.Linear(2, 1)

    def encode(self, obs, task):
        return self._encoder(obs)

    def next(self, z, action, task):
        return self._dynamics(torch.cat((z, action), -1))


def test_layout_scaled_coordinates_and_hvp():
    torch.manual_seed(4)
    model = TinyModel().double()
    layout = ParameterLayout.from_model(model)
    theta = layout.flatten(layout.parameters(model)).detach()
    assert torch.equal(layout.flatten(layout.unflatten(theta)), theta)
    scales = (2., 3.)
    q = layout.scale_vector(theta, scales, inverse=True)
    assert torch.allclose(layout.scale_vector(q, scales), theta)
    target = torch.arange(layout.size, dtype=torch.double)
    loss = lambda: .5 * ((layout.flatten(layout.parameters(model)) - target)**2).sum()
    value, g = gradient(model, loss, layout)
    assert torch.allclose(g, theta-target)
    direction = torch.randn_like(theta)
    assert torch.allclose(hvp(model, loss, direction, layout), direction)
    u = torch.randn_like(theta)
    assert torch.allclose(torch.dot(u,hvp(model,loss,direction,layout)),
                          torch.dot(direction,hvp(model,loss,u,layout)))
    epsilon = 1e-5
    with torch.no_grad():
        for p, d in zip(layout.parameters(model),layout.unflatten(direction)):
            p.add_(epsilon*d)
    _, shifted = gradient(model,loss,layout)
    assert torch.allclose((shifted-g)/epsilon,direction,atol=1e-9)
    with torch.no_grad():
        for p, d in zip(layout.parameters(model),layout.unflatten(direction)):
            p.sub_(epsilon*d)
    # H_q = D H_theta D and g_q = D g_theta.
    scaled_hvp = layout.scale_vector(hvp(model,loss,layout.scale_vector(q,scales),layout),scales)
    assert torch.allclose(scaled_hvp,layout.scale_vector(layout.scale_vector(q,scales),scales))
    assert torch.allclose(layout.scale_vector(g,scales), layout.scale_vector(theta-target,scales))


def test_lanczos_signed_extremes_and_residuals():
    diagonal = torch.tensor([-4.,-1.,2.,7.],dtype=torch.double)
    pairs = lanczos_extremes(lambda v: diagonal*v,4,k=1,iterations=4,seed=3,tolerance=1e-9)
    assert [round(x["value"]) for x in pairs] == [-4,7]
    assert all(x["converged"] and x["relative_residual"] < 1e-9 for x in pairs)


def test_adam_sam_displacements_and_invariance():
    torch.manual_seed(5)
    original = TinyModel().double()
    data = (torch.randn(5,2,dtype=torch.double),torch.randn(5,1,dtype=torch.double),
            torch.randn(5,2,dtype=torch.double))
    outputs = []
    for method in ("adam","sam"):
        model = deepcopy(original)
        layout = prepare_predictor(model)
        frozen = deepcopy(model._encoder.state_dict()), deepcopy(model._reward.state_dict())
        batch = encoded_batch(model,*data)
        optimizer = fresh_adam(model,lr=.01)
        trace = one_step(model,batch,optimizer,method=method,sam_radius=.02 if method=="sam" else None)
        assert torch.equal(trace.parameters_after-trace.parameters_before,trace.displacement)
        assert torch.equal(layout.flatten(layout.parameters(model)).detach(),trace.parameters_after)
        assert all(int(v["step"])==1 for v in optimizer.state.values())
        assert all(torch.equal(frozen[0][k],v) for k,v in model._encoder.state_dict().items())
        assert all(torch.equal(frozen[1][k],v) for k,v in model._reward.state_dict().items())
        if method=="sam":
            assert torch.allclose(trace.epsilon.norm(),torch.tensor(.02,dtype=torch.double))
            assert trace.sam_gradient is not None
        outputs.append(trace)
    assert torch.equal(outputs[0].parameters_before,outputs[1].parameters_before)
    assert outputs[0].optimizer_before==outputs[1].optimizer_before
    assert not torch.equal(outputs[0].displacement,outputs[1].displacement)


def test_actual_adam_step_matches_independent_optimizer():
    torch.manual_seed(12)
    original = TinyModel().double()
    data = (torch.randn(4,2,dtype=torch.double),torch.randn(4,1,dtype=torch.double),
            torch.randn(4,2,dtype=torch.double))
    model, reference = deepcopy(original), deepcopy(original)
    prepare_predictor(model)
    prepare_predictor(reference)
    batch = encoded_batch(model,*data)
    copied_batch = encoded_batch(reference,*data)
    optimizer = fresh_adam(model,lr=.03)
    trace = one_step(model,batch,optimizer,clip_norm=.2)
    comparison = fresh_adam(reference,lr=.03)
    comparison.zero_grad(set_to_none=True)
    from research.dynamics_shift.objectives import one_step_dynamics_mse
    one_step_dynamics_mse(reference,*copied_batch).backward()
    torch.nn.utils.clip_grad_norm_(reference._dynamics.parameters(),.2,error_if_nonfinite=True)
    comparison.step()
    layout = ParameterLayout.from_model(model)
    assert torch.equal(layout.flatten(layout.parameters(model)),
                       layout.flatten(layout.parameters(reference)))
    assert trace.clipped_gradient.norm() <= .2 + 1e-12
    assert trace.preclip_norm >= float(trace.clipped_gradient.norm())


def test_paired_bank_hash_alignment_and_readback(tmp_path):
    arrays = dict(observations=np.ones((3,2)),shifted_observations=np.ones((3,2)),
                  actions=np.ones((3,1)),nominal_next=np.zeros((3,2)),shifted_next=np.ones((3,2)),
                  source_states=np.ones((3,4)),nominal_readback=np.ones(3),shifted_readback=np.full(3,2.))
    metadata = dict(environment_id="HalfCheetah-v5",parameter="bthigh_damping",severity=2.,
                    nominal_parameter=1.,source_bank_sha256="abc")
    assert validate_arrays(arrays,metadata)==3
    path=tmp_path/"bank.npz"
    np.savez_compressed(path,**arrays,metadata=json.dumps(metadata))
    sha=file_sha256(path)
    assert len(load_paired_bank(path,sha).actions)==3
    with pytest.raises(ValueError,match="hash"):
        load_paired_bank(path,"bad")
    arrays["shifted_observations"][0,0]=2
    with pytest.raises(ValueError,match="pre-state"):
        validate_arrays(arrays,metadata)
    arrays["shifted_observations"][0,0]=1
    arrays["shifted_readback"][0]=1
    with pytest.raises(ValueError,match="readback"):
        validate_arrays(arrays,metadata)

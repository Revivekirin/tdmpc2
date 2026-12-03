"""Focused CPU numerical and provenance checks for P0/P1."""
import hashlib
import json
from pathlib import Path
import sys
from copy import deepcopy

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tdmpc2"))
from research.dynamics_shift.predictor_update import predictor_step
from research.dynamics_shift.fixed_replay_trajectory import (
    minibatch_tape, load_fixed_stream, validate_bank_partition, select_radius, RADII)
from research.dynamics_shift.gradient_curvature import ParameterLayout, gradient, hvp, lanczos_extremes


def fixture():
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2)).double()
    x = torch.randn(8, 3, dtype=torch.double)
    y = torch.randn(8, 2, dtype=torch.double)
    return model, lambda: (model(x)-y).square().mean()


def test_adam_golden_parity_and_rho_zero():
    model, loss = fixture()
    copy = deepcopy(model)
    baseline = torch.optim.Adam(copy.parameters(),lr=1e-3)
    actual = torch.optim.Adam(model.parameters(),lr=1e-3)
    baseline.zero_grad(set_to_none=True)
    x = torch.randn(8,3,dtype=torch.double)
    y = torch.randn(8,2,dtype=torch.double)
    # Golden update is the original _optimizer_steps ordering.
    old=lambda m:(m(x)-y).square().mean()
    old(copy).backward()
    norm=torch.nn.utils.clip_grad_norm_(list(copy.parameters()),10.,error_if_nonfinite=True)
    baseline.step()
    trace=predictor_step(list(model.parameters()),actual,lambda:old(model),clip_norm=10.)
    assert trace.preclip_norm == pytest.approx(float(norm),abs=1e-14)
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),copy.parameters()))
    assert trace.optimizer_steps == 1
    assert all(torch.equal(a["exp_avg"],b["exp_avg"]) for a,b in zip(actual.state.values(),baseline.state.values()))
    zero=deepcopy(model)
    opt_zero=torch.optim.Adam(zero.parameters(),lr=1e-3)
    opt_adam=torch.optim.Adam(model.parameters(),lr=1e-3)
    predictor_step(list(zero.parameters()),opt_zero,lambda:old(zero),strategy="sam_adam",sam_radius=0.)
    predictor_step(list(model.parameters()),opt_adam,lambda:old(model),strategy="adam")
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),zero.parameters()))


def test_sam_same_batch_restoration_one_advance_and_frozen_buffer():
    model,_=fixture()
    frozen=torch.nn.BatchNorm1d(2).double().eval()
    frozen.requires_grad_(False)
    fixed=deepcopy(frozen.state_dict())
    x=torch.ones(8,3,dtype=torch.double); y=torch.zeros(8,2,dtype=torch.double)
    calls=[]
    def loss():
        calls.append(x.detach().clone())
        return (frozen(model(x))-y).square().mean()
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    trace=predictor_step(list(model.parameters()),opt,loss,strategy="sam_adam",sam_radius=1e-3)
    assert len(calls)==2 and torch.equal(calls[0],calls[1])
    assert trace.optimizer_steps==1 and trace.sam_gradient_norm is not None
    assert all(torch.equal(fixed[k],v) for k,v in frozen.state_dict().items())
    for state in opt.state.values(): assert int(state["step"])==1
    model2,_=fixture(); original=deepcopy(model2.state_dict()); opt2=torch.optim.Adam(model2.parameters(),lr=1e-3)
    n=0
    def failing():
        nonlocal n
        n+=1
        if n==2: raise RuntimeError("second pass")
        return model2(x).square().mean()
    with pytest.raises(RuntimeError,match="second pass"):
        predictor_step(list(model2.parameters()),opt2,failing,strategy="sam_adam",sam_radius=1e-3)
    assert all(torch.equal(original[k],v) for k,v in model2.state_dict().items())
    assert not opt2.state


def test_tape_repeat_counts_partition_and_selection():
    a,ha=minibatch_tape(); b,hb=minibatch_tape()
    assert np.array_equal(a,b) and ha==hb==hashlib.sha256(a.tobytes()).hexdigest()
    assert a.shape==(50,64) and all(len(set(row))==64 for row in a)
    for _ in range(4): assert np.array_equal(a,minibatch_tape()[0])
    validate_bank_partition(["train"],[(41000002,"shifted","dev")],[(43000012,"shifted","eval")])
    for dev,ev in [([(43000012,"x","d")],[(43000013,"y","e")]),
                   ([(41000002,"x","same")],[(43000012,"y","same")])]:
        with pytest.raises(ValueError): validate_bank_partition(["train"],dev,ev)
    assert select_radius({r:1. for r in RADII})==min(RADII)


def test_50_updates_save_load_and_hvp_numerics(tmp_path):
    model,_=fixture(); model._dynamics=model[0]  # a tiny predictor with a stable layout
    for p in model.parameters(): p.requires_grad_(False)
    for p in model._dynamics.parameters(): p.requires_grad_(True)
    layout=ParameterLayout.from_model(model)
    x=torch.randn(8,3,dtype=torch.double); y=torch.randn(8,4,dtype=torch.double)
    loss=lambda:(model._dynamics(x)-y).square().mean()
    v=torch.randn(layout.size,dtype=torch.double); v/=v.norm()
    h=hvp(model,loss,v,layout)
    base=layout.flatten(tuple(p.detach().clone() for p in layout.parameters(model)))
    eps=1e-5
    with torch.no_grad():
        for p,d in zip(layout.parameters(model),layout.unflatten(eps*v)):p.add_(d)
    gp=gradient(model,loss,layout)[1].detach()
    with torch.no_grad():
        for p,d in zip(layout.parameters(model),layout.unflatten(-2*eps*v)):p.add_(d)
    gm=gradient(model,loss,layout)[1].detach()
    with torch.no_grad():
        for p,b in zip(layout.parameters(model),layout.unflatten(base)):p.copy_(b)
    assert torch.allclose(h,(gp-gm)/(2*eps),atol=1e-8,rtol=1e-6)
    w=torch.randn_like(v)
    assert torch.dot(w,h)==pytest.approx(float(torch.dot(v,hvp(model,loss,w,layout))),rel=1e-10)
    pairs=lanczos_extremes(lambda z:hvp(model,loss,z,layout),layout.size,k=1,iterations=layout.size,
                           dtype=torch.double,tolerance=1e-7)
    assert all(p["converged"] for p in pairs)
    opt=torch.optim.Adam(model._dynamics.parameters(),lr=1e-3)
    tape,_=minibatch_tape(8,steps=50,batch_size=4,seed=17)
    for row in tape:
        xx=x[row]; yy=y[row]
        trace=predictor_step(list(model._dynamics.parameters()),opt,
                             lambda xx=xx,yy=yy:(model._dynamics(xx)-yy).square().mean(),
                             strategy="sam_adam",sam_radius=1e-4)
    assert trace.optimizer_steps==50
    path=tmp_path/"snapshot.pt"
    torch.save(dict(predictor=model._dynamics.state_dict(),optimizer=opt.state_dict()),path)
    restored=deepcopy(model); restored_opt=torch.optim.Adam(restored._dynamics.parameters(),lr=1e-3)
    data=torch.load(path,weights_only=False)
    restored._dynamics.load_state_dict(data["predictor"]);restored_opt.load_state_dict(data["optimizer"])
    assert all(torch.equal(a,b) for a,b in zip(model._dynamics.parameters(),restored._dynamics.parameters()))
    assert all(int(s["step"])==50 for s in restored_opt.state.values())


def test_local_historical_stream_identity():
    root=Path(__file__).resolve().parents[1]
    run=root/"results/nsgym/dynamics-only-750k-v1/runs/fixed-frozen/bthigh_damping-k2-frozen-seed42000001"
    nominal=root/"results/nsgym/nominal-server4-20261108-nohup-01/checkpoint-000750000/metadata.json"
    if not run.exists() or not nominal.exists(): pytest.skip("Historical data is not installed")
    sha=json.loads(nominal.read_text())["model_sha256"]
    (o,a,n),hashes=load_fixed_stream(run,expected_checkpoint_sha256=sha)
    assert o.shape==(3000,17) and a.shape==(3000,6) and n.shape==(3000,17)
    assert len(set(hashes))==3


def test_single_panel_plot_and_interrupted_run_recovery(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[1] / "experiments/nsgym/scripts/run_fixed_replay_trajectory.py"
    spec = importlib.util.spec_from_file_location("fixed_replay_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tape = tmp_path / "minibatch_tape.npy"
    np.save(tape, np.zeros((50,64), dtype=np.int32))
    from research.dynamics_shift.checkpoints import file_sha256
    manifest = dict(status="PASS", selected_radius=RADII[0], tape_sha256="recorded",
                    tape_file_sha256=file_sha256(tape))
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    arms=("adam",)+tuple(f"sam_{r:g}" for r in RADII)
    updates=[dict(arm=arm,step=step,optimizer_steps=step,training_batch_loss=1./step,
                  raw_gradient_norm=1.,sam_second_gradient_norm="" if arm=="adam" else 1.,
                  displacement_norm=.1,update_cosine=.5)
             for arm in arms for step in range(1,51)]
    milestones=[dict(arm=arm,step=step,nominal_h1=1.,shifted_h1=2.,nominal_h3=3.,
                     shifted_h3=4.,directional_curvature="" if step==0 else .1,
                     eigenspace_alignment="" if step==0 else .2)
                for arm in arms for step in (0,1,5,10,25,50)]
    module.rows_csv(tmp_path/"updates.csv",updates)
    module.rows_csv(tmp_path/"milestones.csv",milestones)
    for arm in arms:
        for step in (0,1,5,10,25,50):
            (tmp_path/f"snapshot-{arm}-{step:02d}.pt").touch()
    module.render_existing(tmp_path)
    result=json.loads((tmp_path/"manifest.json").read_text())
    assert result["status"]=="PASS" and len(result["figure_sha256"])==4
    assert all((tmp_path/name).is_file() for name in result["figure_sha256"])

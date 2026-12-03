"""CPU-only fixed-path, matching, provenance and resume checks."""

import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tdmpc2"), str(ROOT / "experiments/nsgym/scripts")]
from research.dynamics_shift.checkpoints import model_hashes, state_hash  # noqa: E402
from research.dynamics_shift.flatness import PredictorGeometry, predictor_perturbation  # noqa: E402
from research.dynamics_shift.flatness_followups import (  # noqa: E402
    RADII, bisect_match, intervention_hash, layer_norms, match_calibration,
    noncollapsed_ceiling, scaled_direction, validate_heldout_match,
)
from run_flatness_followups import _append, _calibration_banks, _open_rows, _row_hash  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._dynamics = torch.nn.Linear(2, 1, dtype=torch.float64)
        self._encoder = torch.nn.Linear(1, 1, dtype=torch.float64)
        self._reward = torch.nn.Linear(1, 1, dtype=torch.float64)
        self._Qs = torch.nn.Linear(1, 1, dtype=torch.float64)
        self._target_Qs_params = torch.nn.Linear(1, 1, dtype=torch.float64)
        self._pi = torch.nn.Linear(1, 1, dtype=torch.float64)


def test_saved_direction_identity_and_exact_fixed_path(tmp_path):
    model = Tiny()
    geometry = PredictorGeometry.from_model(model)
    saved = tuple(.003*x for x in geometry.random_direction(model, 7))
    tensors = {name:value for name,value in zip(geometry.names,saved)}
    path=tmp_path/"direction.pt";torch.save(tensors,path)
    loaded=torch.load(path,map_location="cpu",weights_only=True)
    assert state_hash(loaded)==state_hash(tensors)
    assert intervention_hash(geometry,saved)==state_hash(tensors)
    assert all(torch.equal(loaded[name],tensors[name]) for name in loaded)
    for radius in RADII:
        delta=scaled_direction(geometry,model,loaded,radius)
        geometry.verify(delta,radius,boundary=True)
        if radius==0:
            assert all(torch.count_nonzero(x)==0 for x in delta)
        elif radius==.003:
            assert all(torch.equal(x,y) for x,y in zip(delta,saved))
        else:
            assert all(torch.allclose(x/radius,y/.003,rtol=1e-12,atol=1e-12)
                       for x,y in zip(delta,saved))
        assert len(layer_norms(geometry,delta))==len(saved)
    with pytest.raises(ValueError,match="outside"):
        scaled_direction(geometry,model,loaded,.004)
    with pytest.raises(ValueError,match="layout"):
        scaled_direction(geometry,model,{"wrong":saved[0]},.001)


def test_restoration_nonpredictor_and_parameter_identity():
    model=Tiny();geometry=PredictorGeometry.from_model(model)
    before=model_hashes(model)
    objects=tuple((id(p),p.data_ptr()) for p in geometry.parameters(model))
    delta=scaled_direction(geometry,model,{n:.003*d for n,d in
        zip(geometry.names,geometry.random_direction(model,8))},.001)
    with predictor_perturbation(model,geometry,delta,.001):
        changed=model_hashes(model)
        assert changed["dynamics"]!=before["dynamics"]
        assert changed["encoder"]==before["encoder"]
    assert model_hashes(model)==before
    assert tuple((id(p),p.data_ptr()) for p in geometry.parameters(model))==objects


def test_calibration_matching_and_no_overlap():
    curves={"optimized_nominal":[(0,0),(.001,.001),(.002,.002)],
            "optimized_shifted":[(0,0),(.001,.002),(.002,.004)]}
    before=match_calibration(curves,max_radius=.002)
    assert before["status"]=="ELIGIBLE" and before["epsilon"]==pytest.approx(.001)
    # Control returns are not an input to the matching rule.
    for direction,slope in (("optimized_nominal",1.),("optimized_shifted",2.)):
        result=bisect_match(lambda r:slope*r,before["intervals"][direction],
                            before["epsilon"],tolerance=1e-10)
        assert result["status"]=="MATCHED"
        assert result["radius"]==pytest.approx(.001/slope)
    assert match_calibration({"optimized_nominal":curves["optimized_nominal"],
        "optimized_shifted":[(0,0),(.001,-.001)]},max_radius=.001)["status"]=="NO_OVERLAP"
    assert match_calibration({"optimized_nominal":[(0,0),(.001,5e-7)],
        "optimized_shifted":[(0,0),(.001,8e-7)]},max_radius=.001)["status"]=="NO_OVERLAP"
    assert bisect_match(lambda r:r,(0,.001),.002,tolerance=1e-9)["status"]=="NO_OVERLAP"
    assert bisect_match(lambda r:0. if r==0 else 1.,(0,.001),.5,
                        tolerance=.01,iterations=2)["status"]=="OUT_OF_TOLERANCE"


def test_noncollapsed_eligibility_is_consecutive_and_seed_paired():
    rows=[]
    for radius in RADII[1:]:
        for seed in range(43000007,43000012):
            ret=100. if radius<.001 else (45. if seed==43000007 else 100.)
            rows.append(dict(model="frozen",condition="nominal",direction="optimized_shifted",
                radius=radius,evaluation_seed=seed,status="PASS",baseline_return=100.,episode_return=ret))
    assert noncollapsed_ceiling(rows,"frozen","nominal")==.0006
    assert noncollapsed_ceiling(rows,"frozen","shifted")==0


def test_heldout_validation_rejects_mismatched_loss():
    good={"optimized_nominal":[.0001]*5,"optimized_shifted":[.000105]*5}
    assert validate_heldout_match(.0001,good)["status"]=="MATCHED"
    bad={**good,"optimized_shifted":[.00014]*5}
    assert validate_heldout_match(.0001,bad)["status"]=="OUT_OF_TOLERANCE"


def test_calibration_validation_bank_separation(tmp_path):
    source=tmp_path/"source"
    bank_root=tmp_path/"banks"
    source.mkdir();bank_root.mkdir();banks=[]
    for seed in (1,12,13,14,15,16):
        path=bank_root/f"condition-02-seed-430000{seed:02d}.npz"
        np.savez(path,observations=np.array([[0.],[float(seed)]],dtype=np.float32),
                 actions=np.array([[0.]],dtype=np.float32))
        banks.append((path,hashlib.sha256(path.read_bytes()).hexdigest()))
    index=[dict(file=path.name,sha256=sha,seed=int(path.stem.rsplit("-",1)[-1]),
                source="closed_loop_frozen",condition=dict(family="damping",
                parameter="bthigh_damping",severity=1.,schedule="fixed"))
           for path,sha in banks[1:]]
    (bank_root/"dataset_index.json").write_text(json.dumps(index))
    manifest=dict(calibration_bank=dict(path=str(banks[0][0]),sha256=banks[0][1]),
        heldout_banks=[])
    folder=source/"frozen_cal_nominal";folder.mkdir()
    (folder/"manifest.json").write_text(json.dumps(manifest))
    args=SimpleNamespace(flatness_root=source,bank_root=bank_root)
    calibration,heldout=_calibration_banks(args,"frozen","nominal")
    assert calibration[1] not in {sha for _,sha in heldout}
    index[0]["sha256"]=calibration[1]
    (bank_root/"dataset_index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError):
        _calibration_banks(args,"frozen","nominal")


def test_interrupted_rows_resume_and_tamper_rejection(tmp_path):
    old=[dict(model="frozen",condition="nominal",evaluation_seed="43000007",direction="baseline",
         radius="0",perturbation_tensor_sha256="",checkpoint_sha256="a",
         prediction_bank_sha256="b",fixed_bank_base_loss="1",fixed_bank_perturbed_loss="1",
         fixed_bank_loss_change="0",episode_return="10",baseline_return="10",
         paired_delta_return="0",episode_length="1000",initial_observation_sha256="c",
         nominal_damping="6",applied_damping="6")]
    plan=dict(plan_sha256="x")
    args=SimpleNamespace(output=tmp_path)
    path,rows,seen=_open_rows(args,plan,old,"E1_FIXED_PATH")
    assert len(rows)==1 and len(seen)==1
    path,rows,seen=_open_rows(args,plan,old,"E1_FIXED_PATH")
    assert len(rows)==1 and rows[0]["row_sha256"]==_row_hash(rows[0])
    new={**rows[0],"direction":"random_plus","radius":"0.001","actual_radius":"0.001",
         "reused":"0","perturbation_tensor_sha256":"direction-hash"}
    _append(path,new)
    path,rows,seen=_open_rows(args,plan,old,"E1_FIXED_PATH")
    assert len(rows)==2 and len(seen)==2
    text=path.read_text().replace("1000","999",1)
    path.write_text(text)
    with pytest.raises(ValueError,match="changed"):
        _open_rows(args,plan,old,"E1_FIXED_PATH")

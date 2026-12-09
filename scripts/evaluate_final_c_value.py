#!/usr/bin/env python3
"""Evaluate Final-C fixed-action H3 value robustness using completed Final-B cells."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tdmpc2"))
sys.path.insert(0,str(ROOT/"scripts"))
from research.dynamics_shift import final_b_evaluation as fb  # noqa: E402
from research.dynamics_shift import final_c_value as core  # noqa: E402
from research.dynamics_shift import p4a_evaluation as p4a  # noqa: E402
from evaluate_p4a_checkpoints import gpu_available  # noqa: E402
from evaluate_final_b_checkpoints import atomic_json  # noqa: E402


def raw_path(output,cell):
    return Path(output)/"raw"/(fb.digest(cell["run_id"])+".json")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","status","aggregate","render"))
    parser.add_argument("--p3-root",type=Path)
    parser.add_argument("--reuse-root",type=Path)
    parser.add_argument("--nominal-checkpoint",type=Path)
    parser.add_argument("--shifted-bank",type=Path)
    parser.add_argument("--final-b-output",type=Path)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--min-free-mib",type=int,default=12000)
    parser.add_argument("--max-util",type=int,default=90)
    parser.add_argument("--discount",type=float,default=0.995)
    args=parser.parse_args()
    output=args.output_dir.resolve()
    if args.action=="status":
        print((output/"state.json").read_text() if (output/"state.json").is_file()
              else json.dumps({"status":"NOT_STARTED"}))
        return
    if args.action=="render":
        from research.dynamics_shift.final_c_value_figures import render
        print(json.dumps(dict(figures=render(output)),indent=2))
        return
    if not all((args.p3_root,args.reuse_root,args.nominal_checkpoint,args.shifted_bank,args.final_b_output)):
        parser.error("Provide P3, reuse, nominal, shifted-bank and completed Final-B paths")
    if not 0<args.discount<=1:
        parser.error("Invalid discount")
    cells,banks,queue,nominal_sha=fb.select_cells(args.p3_root,args.reuse_root,
                                                    args.nominal_checkpoint,args.shifted_bank)
    final_b=Path(args.final_b_output)
    bstate=json.loads((final_b/"state.json").read_text())
    bmanifest=json.loads((final_b/"manifest.json").read_text())
    if bstate.get("status")!="PASS" or bstate.get("completed_cells")!=len(cells):
        raise ValueError("Final-B must be complete")
    if (bmanifest.get("nominal_sha256")!=nominal_sha or bmanifest.get("horizons")!=[1,3] or
        bmanifest.get("geometry_count")!=64 or bmanifest.get("ascent_steps")!=6 or
        bmanifest.get("bank_identity")!={fb.condition_label(k):fb.digest([r["sha256"] for r in v])
                                           for k,v in banks.items()}):
        raise ValueError("Final-B protocol is incompatible")
    braw=lambda cell:final_b/"raw"/(fb.digest(cell["run_id"])+".json")
    if any(not braw(cell).is_file() for cell in cells):
        raise ValueError("Final-B raw direction/profile coverage is incomplete")
    protocol=dict(schema_version=1,reference="recorded_frozen_policy_action_sequences",
                  value_definition="discounted_H3_reward_sum_without_terminal_Q",
                  discount=args.discount,horizon=core.HORIZON,stride=core.STRIDE,
                  directions=list(core.DIRECTIONS),radii=list(core.RADII),
                  final_b_revision=bstate["evaluation_revision"],
                  final_b_manifest_sha256=p4a.file_sha(final_b/"manifest.json"),
                  p3_revision=queue["revision"],nominal_sha256=nominal_sha,
                  bank_identity=bmanifest["bank_identity"],
                  geometry_subset="Final-B saved 64-transition indices",
                  theory_bound_status="empirical_only_uncertified_population_sharpness_and_Lipschitz")
    paths=[ROOT/"scripts/evaluate_final_c_value.py",
           ROOT/"tdmpc2/research/dynamics_shift/final_c_value.py",
           ROOT/"tdmpc2/research/dynamics_shift/final_c_value_figures.py",
           ROOT/"tdmpc2/research/dynamics_shift/final_b_evaluation.py",
           ROOT/"tdmpc2/research/dynamics_shift/geometry_metrics.py"]
    protocol["source_hashes"]={str(p.relative_to(ROOT)):p4a.file_sha(p) for p in paths}
    if args.action=="plan":
        print(json.dumps(dict(target_cells=len(cells),conditions=len(banks),
                              e2_cells=240,e4_cells=24,frozen_cells=10,
                              direction_radius_cells=len(cells)*len(core.DIRECTIONS)*len(core.RADII),
                              reference="matched recorded actions and real rewards; H3 without Q",
                              protocol=protocol),indent=2))
        return
    if args.action=="run":
        if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(args.gpu):
            parser.error("CUDA_VISIBLE_DEVICES must match --gpu")
        if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip():
            parser.error("Run from a clean fixed revision")
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        protocol["evaluation_revision"]=revision
    manifest=output/"manifest.json"
    if manifest.is_file():
        saved=json.loads(manifest.read_text())
        if saved!=dict(protocol,evaluation_revision=saved.get("evaluation_revision")):
            raise ValueError("Output protocol changed")
        revision=saved["evaluation_revision"]
    elif args.action=="run":
        output.mkdir(parents=True,exist_ok=True)
        atomic_json(manifest,protocol)
    else:raise FileNotFoundError("Final-C output manifest does not exist")
    if args.action=="aggregate":
        counts=core.aggregate(output,cells,raw_path,final_b)
        if counts["completed_cells"]==len(cells):
            from research.dynamics_shift.final_c_value_figures import render
            counts["figure_count"]=len(render(output))
        print(json.dumps(counts,indent=2))
        return
    lock=(output/"launcher.lock").open("a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:parser.error("Another Final-C evaluator holds the lock")
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    loaded_shift=None;loaded_banks=None;started=time.time()
    for index,cell in enumerate(cells,1):
        if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=revision:
            raise RuntimeError("Evaluation revision changed")
        if any(p4a.file_sha(p)!=protocol["source_hashes"][str(p.relative_to(ROOT))] for p in paths):
            raise RuntimeError("Evaluation source changed")
        source=raw_path(output,cell)
        sha=p4a.file_sha(cell["checkpoint"])
        if source.is_file():
            saved=json.loads(source.read_text())
            if saved.get("run_id")!=cell["run_id"] or saved.get("snapshot_sha256")!=sha or saved.get("restoration_status")!="PASS":
                raise ValueError("Incompatible existing Final-C cell")
            continue
        state=dict(status="RUNNING",launcher_pid=os.getpid(),completed_cells=index-1,
                   target_cells=len(cells),active_run=cell["run_id"],elapsed_seconds=time.time()-started)
        atomic_json(output/"state.json",state)
        while True:
            ready,free,util=gpu_available(args.gpu,args.min_free_mib,args.max_util)
            if ready:break
            state["waiting_gpu"]=dict(free_mib=free,utilization_percent=util)
            atomic_json(output/"state.json",state)
            time.sleep(60)
        if loaded_shift!=cell["shift"]:
            loaded_shift=cell["shift"]
            loaded_banks=[core.load_bank(args.shifted_bank,row) for row in banks[loaded_shift]]
        b=json.loads(braw(cell).read_text())
        if b.get("snapshot_sha256")!=sha or b.get("bank_identity")!=protocol["bank_identity"][fb.condition_label(loaded_shift)]:
            raise ValueError("Final-B raw cell/checkpoint/bank mismatch")
        result=core.evaluate_cell(cell,banks[loaded_shift],loaded_banks,args.nominal_checkpoint,b,discount=args.discount)
        result.update(run_id=cell["run_id"],snapshot_sha256=sha,
                      final_b_raw_sha256=p4a.file_sha(braw(cell)))
        atomic_json(source,result)
        print(f"PASS {index}/{len(cells)} {cell['run_id']}",flush=True)
        if index%10==0:print(json.dumps(core.aggregate(output,cells,raw_path,final_b)),flush=True)
    counts=core.aggregate(output,cells,raw_path,final_b)
    if counts["completed_cells"]==len(cells):
        expected=dict(bank_rows=274*20*2*4,summary_rows=274*2*4,
                      paired_rows=4*10*3*2*4,theory_rows=274*3*2)
        if any(counts[key]!=value for key,value in expected.items()):
            raise ValueError(f"Final-C coverage differs: {counts}; expected {expected}")
        from research.dynamics_shift.final_c_value_figures import render
        counts["figure_count"]=len(render(output))
    atomic_json(output/"state.json",dict(status="PASS" if counts["completed_cells"]==len(cells) else "PARTIAL",
                launcher_pid=os.getpid(),evaluation_revision=revision,**counts,
                pending_cells=len(cells)-counts["completed_cells"],elapsed_seconds=time.time()-started))
    print(json.dumps(counts,indent=2),flush=True)


if __name__=="__main__":main()

#!/usr/bin/env python3
"""Final read-only terminal-Q and full-score evaluation on 10 shifted conditions."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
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
from research.dynamics_shift import final_c_value as fc  # noqa: E402
from research.dynamics_shift import p4a_evaluation as p4a  # noqa: E402
from research.dynamics_shift import terminal_q_analysis as core  # noqa: E402
from evaluate_final_b_checkpoints import atomic_json  # noqa: E402
from evaluate_p4a_checkpoints import gpu_available  # noqa: E402


def raw_path(output,cell):
    return Path(output)/"raw"/(fb.digest(cell["run_id"])+".json")


def source_sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","status","aggregate","render"))
    parser.add_argument("--p3-root",type=Path)
    parser.add_argument("--reuse-root",type=Path)
    parser.add_argument("--nominal-checkpoint",type=Path)
    parser.add_argument("--shifted-bank",type=Path)
    parser.add_argument("--control-csv",type=Path)
    parser.add_argument("--final-b-output",type=Path)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--min-free-mib",type=int,default=12000)
    parser.add_argument("--max-util",type=int,default=90)
    args=parser.parse_args()
    output=args.output_dir.resolve()
    if args.action=="status":
        print((output/"state.json").read_text() if (output/"state.json").is_file()
              else json.dumps({"status":"NOT_STARTED"}))
        return
    if args.action=="render":
        from research.dynamics_shift.terminal_q_figures import render
        print(json.dumps(dict(figures=render(output)),indent=2));return
    if not all((args.p3_root,args.reuse_root,args.nominal_checkpoint,args.shifted_bank,
                args.control_csv,args.final_b_output)):
        parser.error("Provide P3/reuse/nominal/bank/control/Final-B paths")
    cells,banks,queue,nominal_sha=core.select_cells(args.p3_root,args.reuse_root,
                                                     args.nominal_checkpoint,args.shifted_bank)
    planner_config=core.audit_planner_config(args.nominal_checkpoint)
    for records in banks.values():
        if any(r.get("source")!="closed_loop_frozen" for r in records):
            raise ValueError("Reference bank policy is not frozen closed-loop MPC")
    bstate=json.loads((args.final_b_output/"state.json").read_text())
    bmanifest=json.loads((args.final_b_output/"manifest.json").read_text())
    if (bstate.get("status")!="PASS" or bstate.get("completed_cells")!=274 or
        bmanifest.get("nominal_sha256")!=nominal_sha or bmanifest.get("horizons")!=[1,3] or
        bmanifest.get("bank_identity")!={fb.condition_label(k):fb.digest([r["sha256"] for r in v])
                                         for k,v in banks.items()}):
        raise ValueError("Completed Final-B input does not match")
    protocol=dict(schema_version=1,selection="frozen_plus_four_adam_10_shifts_three_seeds_final10k",
                  p3_revision=queue["revision"],nominal_sha256=nominal_sha,
                  bank_identity={fb.condition_label(k):fb.digest([r["sha256"] for r in v]) for k,v in banks.items()},
                  final_b_revision=bstate["evaluation_revision"],
                  control_sha256=p4a.file_sha(args.control_csv),
                  horizon=core.HORIZON,discount=core.DISCOUNT,window_start=core.START,
                  reference_policy="frozen_closed_loop_MPC",
                  terminal_action="recorded_frozen_MPC_action_at_H",
                  reference_return="observed_discounted_simulator_reward_tail_to_1000_step_truncation",
                  q_aggregation="online_two_shared_heads_decoded_then_mean",
                  reward_decoding="two_hot_inv",
                  q_reference_matches_td_target_policy=False)
    protocol["planner_config"]=planner_config
    paths=[ROOT/"scripts/evaluate_terminal_q.py",
           ROOT/"tdmpc2/research/dynamics_shift/terminal_q_analysis.py",
           ROOT/"tdmpc2/research/dynamics_shift/terminal_q_figures.py",
           ROOT/"tdmpc2/research/dynamics_shift/final_c_value.py",
           ROOT/"tdmpc2/research/dynamics_shift/checkpoint_control_runner.py",
           ROOT/"tdmpc2/tdmpc2.py",ROOT/"tdmpc2/common/world_model.py"]
    protocol["source_hashes"]={str(p.relative_to(ROOT)):source_sha(p) for p in paths}
    if args.action=="plan":
        print(json.dumps(dict(target_cells=len(cells),conditions=len(banks),
                              bank_trajectories_per_condition=20,reference_windows=200,
                              expected_terminal_metric_rows=2600,
                              simulator_rollouts_to_add=0,protocol=protocol),indent=2));return
    if args.action=="run":
        if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(args.gpu):
            parser.error("CUDA_VISIBLE_DEVICES must match --gpu")
        if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip():
            parser.error("Run from a clean fixed revision")
        protocol["evaluation_revision"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    manifest=output/"manifest.json"
    if manifest.is_file():
        saved=json.loads(manifest.read_text())
        if saved!=dict(protocol,evaluation_revision=saved.get("evaluation_revision")):
            raise ValueError("Terminal-Q protocol changed; use a new output")
        revision=saved["evaluation_revision"]
    elif args.action=="run":
        output.mkdir(parents=True,exist_ok=True);atomic_json(manifest,protocol)
        revision=protocol["evaluation_revision"]
    else:raise FileNotFoundError("No terminal-Q manifest")
    if args.action=="aggregate":
        counts=core.aggregate(output,cells,raw_path,args.control_csv,args.final_b_output)
        if counts["completed_cells"]==130:
            from research.dynamics_shift.terminal_q_figures import render
            counts["figure_count"]=len(render(output))
        print(json.dumps(counts,indent=2));return
    lock=(output/"launcher.lock").open("a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:parser.error("Another terminal-Q evaluator holds the lock")
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    loaded_shift=None;loaded_data=None;references=None;started=time.time()
    reference_path=output/"terminal_q_reference.csv"
    (output/"reference_semantics.md").write_text(core.semantics_text(planner_config))
    reference_rows=[]
    for shift,records in banks.items():
        loaded=[fc.load_bank(args.shifted_bank,row) for row in records]
        reference_rows.extend(dict(condition=fb.condition_label(shift),**r)
                              for r in core.make_reference(records,loaded))
    if len(reference_rows)!=200:raise ValueError("Reference bank coverage differs")
    fb.write_csv(reference_path,[dict(r,action_h=json.dumps(r["action_h"]),
                                  terminal_observation=json.dumps(r["terminal_observation"]))
                                 for r in reference_rows])
    reference_by_shift={fb.condition_label(shift):[r for r in reference_rows
                         if r["condition"]==fb.condition_label(shift)] for shift in banks}
    for index,cell in enumerate(cells,1):
        if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=revision:
            raise RuntimeError("Evaluation revision changed")
        if any(source_sha(p)!=protocol["source_hashes"][str(p.relative_to(ROOT))] for p in paths):
            raise RuntimeError("Evaluation source changed")
        source=raw_path(output,cell);sha=p4a.file_sha(cell["checkpoint"])
        if source.is_file():
            prior=json.loads(source.read_text())
            if prior.get("run_id")!=cell["run_id"] or prior.get("snapshot_sha256")!=sha or prior.get("restoration_status")!="PASS":
                raise ValueError("Existing raw cell is incompatible")
            continue
        state=dict(status="RUNNING",launcher_pid=os.getpid(),completed_cells=index-1,
                   target_cells=len(cells),active_run=cell["run_id"],elapsed_seconds=time.time()-started)
        atomic_json(output/"state.json",state)
        while True:
            ready,free,util=gpu_available(args.gpu,args.min_free_mib,args.max_util)
            if ready:break
            state["waiting_gpu"]=dict(free_mib=free,utilization_percent=util)
            atomic_json(output/"state.json",state);time.sleep(60)
        if loaded_shift!=cell["shift"]:
            loaded_shift=cell["shift"]
            loaded_data=[fc.load_bank(args.shifted_bank,row) for row in banks[loaded_shift]]
            references=reference_by_shift[fb.condition_label(loaded_shift)]
        result=core.evaluate_cell(cell,banks[loaded_shift],loaded_data,references,args.nominal_checkpoint)
        result.update(run_id=cell["run_id"],snapshot_sha256=sha,
                      bank_identity=protocol["bank_identity"][fb.condition_label(loaded_shift)])
        atomic_json(source,result)
        print(f"PASS {index}/{len(cells)} {cell['run_id']}",flush=True)
        if index%10==0:print(json.dumps(core.aggregate(output,cells,raw_path,args.control_csv,args.final_b_output)),flush=True)
    counts=core.aggregate(output,cells,raw_path,args.control_csv,args.final_b_output)
    if counts["completed_cells"]==130:
        if (counts["signed_rows"],counts["integrated_rows"],counts["paired_rows"])!=(2600,130,60):
            raise ValueError(f"Terminal-Q coverage differs: {counts}")
        from research.dynamics_shift.terminal_q_figures import render
        counts["figure_count"]=len(render(output))
    atomic_json(output/"state.json",dict(status="PASS" if counts["completed_cells"]==130 else "PARTIAL",
                launcher_pid=os.getpid(),evaluation_revision=revision,**counts,
                pending_cells=130-counts["completed_cells"],elapsed_seconds=time.time()-started))
    print(json.dumps(counts,indent=2),flush=True)


if __name__=="__main__":main()

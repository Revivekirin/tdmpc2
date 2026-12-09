#!/usr/bin/env python3
"""Run Final-B full-condition fixed-bank prediction and geometry on immutable P3."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import defaultdict
from statistics import mean


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tdmpc2"))
sys.path.insert(0,str(ROOT/"scripts"))
from research.dynamics_shift import final_b_evaluation as core  # noqa: E402
from research.dynamics_shift import p4a_evaluation as p4a  # noqa: E402
from research.dynamics_shift.evaluation_bank import load_trajectory  # noqa: E402
from evaluate_p4a_checkpoints import gpu_available  # noqa: E402


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f".tmp-{os.getpid()}")
    temp.write_text(json.dumps(value,indent=2,default=str))
    temp.replace(path)


def raw_path(output,cell):
    return Path(output)/"raw"/(core.digest(cell["run_id"])+".json")


def write_findings(output,counts):
    output=Path(output)
    geometry=core.read_csv(output/"geometry_final.csv")
    prediction=core.read_csv(output/"prediction_final.csv")
    matched=core.read_csv(output/"paired_flatness_contrasts.csv")
    checkpoint_prediction=defaultdict(lambda:[0.0,0])
    for r in prediction:
        if r["horizon"]!="3" or r["experiment"] not in ("frozen","e2-shifted"):
            continue
        key=(r["run_id"],r["method"],r["training_condition"])
        count=int(r["window_count"])
        checkpoint_prediction[key][0]+=float(r["mean_latent_mse"])*count
        checkpoint_prediction[key][1]+=count
    frozen={condition:total/count for (_,method,condition),(total,count) in checkpoint_prediction.items()
            if method=="Frozen"}
    improvement=defaultdict(list)
    for (_,method,condition),(total,count) in checkpoint_prediction.items():
        if method!="Frozen" and condition in frozen:
            improvement[method].append(frozen[condition]-total/count)
    negative=sum(r["negative_s0"]=="True" for r in geometry)
    s1_bad=sum(r["s1_below_base"]=="True" for r in geometry)
    norm_bad=sum(float(r["perturbation_norm_violation"])>1e-6 for r in geometry)
    estimated_inequality_violations=sum(r["s0_gt_rho_sqrt_s1"]=="True" for r in geometry)
    converged=sum(r["hessian_converged"]=="True" for r in geometry)
    lines=["# Final-B · Full-condition prediction and geometry", "",
           f"Completed checkpoint × own-shift bank cells: {counts['completed_cells']}/{counts['target_cells']}.",
           f"Full-bank H1/H3 trajectory rows: {len(prediction)}; geometry radius rows: {len(geometry)}; paired Adam/SAM rows: {len(matched)}.",
           "All ten nonnominal conditions and three adaptation seeds are required for an overall comparison.",
           "", "## Estimator diagnostics", "",
           f"Negative S0: {negative}; S1 below base gradient²: {s1_bad}; radius violations >1e-6: {norm_bad}.",
           f"Empirical S0 > ρ√S1 estimate: {estimated_inequality_violations}/{len(geometry)} rows; this comparison is not a certified theoretical test.",
           f"Lanczos relative-residual convergence: {converged}/{len(geometry)} radius rows (the same checkpoint estimate repeats across three radii).",
           "", "S0/S1 are finite-search estimates and the 20-iteration maximum algebraic Ritz value is an estimate, not a certified supremum/eigenvalue.",
           "H3 is the configured TD-MPC2 MPC horizon. Prediction uses the full common 20-trajectory held-out bank per condition; geometry uses a fixed stratified 64-transition subset.",
           "The earlier P4-B geometry used 10 transitions and 3 Lanczos iterations. The earlier P5-A used the first trajectory at stride 100. Their numeric rows are preserved but are not pooled with this protocol."]
    lines += ["", "## Frozen-relative H3 prediction", "",
              "Positive values mean lower H3 MSE than matched Frozen on the same shifted bank. Each method has 30 independent adaptation-seed/condition cells.",
              "", "| Method | Mean Frozen − adapted H3 MSE | Improved cells / 30 |",
              "|---|---:|---:|"]
    lines.extend(f"| {method} | {mean(improvement[method]):+.4g} | {sum(x>0 for x in improvement[method])} |"
                 for method in core.METHODS if improvement[method])
    lines += ["", "## Matched SAM − Adam", "",
              "Differences pair the same objective, condition and adaptation seed at evaluation radius 0.01. Negative values favor SAM for MSE or sharpness.",
              "", "| Objective | Pairs | Mean ΔH3 MSE | Mean ΔS1 |",
              "|---|---:|---:|---:|"]
    for objective in ("D1","DH","DQ1","DQH"):
        items=[r for r in matched if r["objective"]==objective and float(r["evaluation_radius"])==0.01]
        if items:
            lines.append(f"| {objective} | {len(items)} | {mean(float(r['h3_mse_sam_minus_adam']) for r in items):+.4g} | {mean(float(r['s1_estimate_sam_minus_adam']) for r in items):+.4g} |")
    (output/"findings.md").write_text("\n".join(lines)+"\n")
    (output/"limitations.md").write_text(
        "# Limitations\n\n- Geometry loss is deterministic fixed-bank H1 latent MSE on 64 transitions; full-bank H1/H3 prediction is a distinct evaluation.\n"
        "- Finite candidate S0/S1, finite-step ascent and finite Lanczos Ritz estimates are not certified global sharpness or Hessian eigenvalues.\n"
        "- One fixed held-out bank per condition is shared by Frozen and every adapted checkpoint. Bank trajectories were generated by the existing frozen policy and are not an independent environment family.\n"
        "- Only final 10k checkpoints and own-shift banks are evaluated. No nominal, H20 or trajectory Jacobian evaluation is added.\n"
        "- E4 training-radius results cover two conditions only. Comparisons with E2 radius 0.01 and D1-Adam use existing trained checkpoints; missing control rows remain missing.\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","status","aggregate","render"))
    parser.add_argument("--p3-root",type=Path)
    parser.add_argument("--reuse-root",type=Path)
    parser.add_argument("--nominal-checkpoint",type=Path)
    parser.add_argument("--shifted-bank",type=Path)
    parser.add_argument("--control-csv",type=Path)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--min-free-mib",type=int,default=12000)
    parser.add_argument("--max-util",type=int,default=90)
    parser.add_argument("--lanczos-iterations",type=int,default=20)
    parser.add_argument("--geometry-count",type=int,default=64)
    parser.add_argument("--prediction-stride",type=int,default=100)
    parser.add_argument("--search-directions",type=int,default=4)
    parser.add_argument("--ascent-steps",type=int,default=6)
    parser.add_argument("--aggregate-every",type=int,default=10)
    args=parser.parse_args()
    output=args.output_dir.resolve()
    if args.action=="status":
        print((output/"state.json").read_text() if (output/"state.json").is_file()
              else json.dumps({"status":"NOT_STARTED"}))
        return
    if args.action=="render":
        from research.dynamics_shift.final_b_figures import render
        figures=render(output)
        print(json.dumps(dict(figure_count=len(figures),output_dir=str(output)),indent=2))
        return
    if not all((args.p3_root,args.reuse_root,args.nominal_checkpoint,args.shifted_bank)):
        parser.error("plan/run/aggregate require P3, reuse, nominal and shifted-bank paths")
    if min(args.lanczos_iterations,args.geometry_count,args.prediction_stride,
           args.search_directions,args.ascent_steps,args.aggregate_every)<1:
        parser.error("Evaluation budgets must be positive")
    cells,banks,queue,nominal_sha=core.select_cells(args.p3_root,args.reuse_root,
                                                      args.nominal_checkpoint,args.shifted_bank)
    protocol=dict(schema_version=1,selection="final_b_all_own_shift_10k_e2_e4_v1",
                  p3_revision=queue["revision"],nominal_sha256=nominal_sha,
                  bank_root=str(args.shifted_bank.resolve()),
                  bank_identity={core.condition_label(shift):core.digest([r["sha256"] for r in rows])
                                 for shift,rows in banks.items()},
                  horizons=[1,3],mpc_horizon=3,prediction_stride=args.prediction_stride,
                  geometry_count=args.geometry_count,lanczos_iterations=args.lanczos_iterations,
                  search_directions=args.search_directions,ascent_steps=args.ascent_steps,
                  radii=list(core.RADII),alpha_grid=list(core.ALPHAS),
                  hessian_relative_tolerance=1e-3,
                  geometry_loss="mean_H1_latent_MSE_64_fixed_transitions",
                  parameter_scope="dynamics_predictor")
    code_paths=(ROOT/"scripts/evaluate_final_b_checkpoints.py",
                ROOT/"tdmpc2/research/dynamics_shift/final_b_evaluation.py",
                ROOT/"tdmpc2/research/dynamics_shift/final_b_figures.py",
                ROOT/"tdmpc2/research/dynamics_shift/geometry_metrics.py",
                ROOT/"tdmpc2/research/dynamics_shift/checkpoint_control_runner.py",
                ROOT/"tdmpc2/research/dynamics_shift/prediction_metrics.py")
    protocol["source_hashes"]={str(path.relative_to(ROOT)):p4a.file_sha(path) for path in code_paths}
    if args.action=="plan":
        print(json.dumps(dict(target_cells=len(cells),e2_cells=240,e4_cells=24,frozen_cells=10,
                              conditions=len(banks),bank_trajectories_per_condition=20,
                              expected_prediction_rows=len(cells)*20*2,
                              expected_geometry_rows=len(cells)*3,
                              prior_p4b_reusable=False,
                              prior_p5a_reusable=False,
                              protocol=protocol),indent=2))
        return
    if args.action=="run":
        if not args.control_csv or not args.control_csv.is_file():
            parser.error("Final-B requires completed P4-A control_metrics.csv for the radius/return figure")
        radius_returns=[r for r in core.radius_return_context(args.control_csv)
                        if r["training_condition"] in ("torso_mass-k1.5","bthigh_damping-k0.5")]
        if len(radius_returns)!=108 or len({(r["training_condition"],r["method"],
                                             r["training_radius"],r["adaptation_seed"])
                                             for r in radius_returns})!=36:
            parser.error("P4-A radius/return coverage differs from 36 runs × 3 evaluation seeds")
        if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(args.gpu):
            parser.error("Set CUDA_VISIBLE_DEVICES to the same physical GPU as --gpu before launch")
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip():
            parser.error("Run from a clean, fixed evaluation revision")
        protocol["evaluation_revision"]=revision
    manifest=output/"manifest.json"
    if manifest.is_file():
        recorded=json.loads(manifest.read_text())
        expected=dict(protocol,evaluation_revision=recorded.get("evaluation_revision"))
        if recorded!=expected:
            raise ValueError("Final-B protocol changed; use a new output directory")
        revision=recorded["evaluation_revision"]
    elif args.action=="run":
        output.mkdir(parents=True,exist_ok=True)
        atomic_json(manifest,protocol)
    else:
        raise FileNotFoundError("No Final-B manifest to aggregate")
    if args.action=="aggregate":
        counts=core.aggregate(output,cells,raw_path,control_csv=args.control_csv)
        if counts["completed_cells"]==len(cells):
            from research.dynamics_shift.final_b_figures import render
            counts["figure_count"]=len(render(output))
            write_findings(output,counts)
        print(json.dumps(counts,indent=2))
        return
    lock=(output/"launcher.lock").open("a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:parser.error("Another Final-B evaluator holds the lock")
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    loaded_condition=None;loaded_data=None
    started=time.time()
    for index,cell in enumerate(cells,1):
        if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=revision:
            raise RuntimeError("Evaluation revision changed during execution")
        if any(p4a.file_sha(path)!=protocol["source_hashes"][str(path.relative_to(ROOT))]
               for path in code_paths):
            raise RuntimeError("Evaluation source changed during execution")
        path=raw_path(output,cell)
        snapshot_sha=p4a.file_sha(cell["checkpoint"])
        if path.is_file():
            saved=json.loads(path.read_text())
            if (saved.get("run_id")!=cell["run_id"] or
                saved.get("snapshot_sha256")!=snapshot_sha or
                saved.get("bank_identity")!=protocol["bank_identity"][core.condition_label(cell["shift"])] or
                saved.get("restoration_status")!="PASS"):
                raise ValueError(f"Incompatible result at {path}")
            continue
        state=dict(status="RUNNING",launcher_pid=os.getpid(),evaluation_revision=revision,
                   target_cells=len(cells),completed_cells=index-1,pending_cells=len(cells)-index+1,
                   active_run=cell["run_id"],elapsed_seconds=time.time()-started)
        atomic_json(output/"state.json",state)
        while True:
            ready,free,util=gpu_available(args.gpu,args.min_free_mib,args.max_util)
            if ready:break
            state["waiting_gpu"]=dict(gpu=args.gpu,free_mib=free,utilization_percent=util)
            atomic_json(output/"state.json",state)
            print(f"WAIT_GPU gpu={args.gpu} free={free}MiB utilization={util}%",flush=True)
            time.sleep(60)
        if loaded_condition!=cell["shift"]:
            loaded_condition=cell["shift"]
            loaded_data=[load_trajectory(args.shifted_bank,row) for row in banks[loaded_condition]]
        os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
        result=core.evaluate_cell(cell,banks[cell["shift"]],loaded_data,args.nominal_checkpoint,
                    geometry_count=args.geometry_count,lanczos_iterations=args.lanczos_iterations,
                    search_directions=args.search_directions,ascent_steps=args.ascent_steps,
                    prediction_stride=args.prediction_stride)
        result.update(run_id=cell["run_id"],snapshot_sha256=snapshot_sha,
                      bank_identity=protocol["bank_identity"][core.condition_label(cell["shift"])])
        atomic_json(path,result)
        print(f"PASS {index}/{len(cells)} {cell['run_id']} seconds={result['runtime_seconds']:.1f}",flush=True)
        if index%args.aggregate_every==0:
            print(json.dumps(core.aggregate(output,cells,raw_path,control_csv=args.control_csv)),flush=True)
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    counts=core.aggregate(output,cells,raw_path,control_csv=args.control_csv)
    if counts["completed_cells"]==len(cells):
        from research.dynamics_shift.final_b_figures import render
        counts["figure_count"]=len(render(output))
        write_findings(output,counts)
    atomic_json(output/"state.json",dict(status="PASS" if counts["completed_cells"]==len(cells) else "PARTIAL",
                launcher_pid=os.getpid(),evaluation_revision=revision,**counts,
                pending_cells=len(cells)-counts["completed_cells"],elapsed_seconds=time.time()-started))
    print(json.dumps(counts,indent=2),flush=True)


if __name__=="__main__":
    main()

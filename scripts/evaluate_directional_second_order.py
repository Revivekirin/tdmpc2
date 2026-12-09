#!/usr/bin/env python3
"""Evaluate saved P3 milestone displacements with exact-bank H1 HVPs."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tdmpc2"))
from research.dynamics_shift import directional_second_order as core  # noqa: E402
from research.dynamics_shift.p4c1_analysis import aggregate_control,read_csv,write_csv  # noqa: E402


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    os.replace(temp,path)


def aggregate(output,geometry,control):
    output=Path(output)
    manifest=json.loads((output/"manifest.json").read_text())
    jobs=json.loads((output/"jobs.json").read_text())
    raw=[]
    for job in jobs:
        path=output/"raw"/(job["job_id"]+".json")
        if not path.is_file():continue
        row=json.loads(path.read_text())
        if row["job_id"]!=job["job_id"] or row["from_sha256"]!=job["from_sha256"] or row["to_sha256"]!=job["to_sha256"] or row["bank_sha256"]!=job["bank_sha256"] or row["restoration_status"]!="PASS":
            raise ValueError(f"Incompatible saved result: {path}")
        raw.append(row)
    control_rows=read_csv(control)
    if control_rows and "episode_return" in control_rows[0]:
        control_rows,_=aggregate_control(control_rows)
    enriched=core.enrich(raw,read_csv(geometry),control_rows)
    summary=core.approximation_summary(enriched) if enriched else []
    mismatch=core.nominal_mismatch(enriched)
    write_csv(output/"tables/directional_loss_pairs.csv",enriched)
    write_csv(output/"tables/approximation_summary.csv",summary)
    write_csv(output/"tables/nominal_first_order_mismatch.csv",mismatch)
    figs,return_pairs=core.render_figures(output/"figures",enriched)
    report=["# Directional second-order loss change","",
            f"Measured bank-level pairs: {len(enriched)}/{len(jobs)}. Held-out return change available for {return_pairs} pairs.",
            f"Nominal first-order-negative/actual-positive cases: {len(mismatch)}.",
            f"Second-order sign explains {sum(r['second_order_predicts_increase'] for r in mismatch)}/{len(mismatch)} of those cases; integrated curvature sign explains {sum(r['integrated_predicts_increase'] for r in mismatch)}/{len(mismatch)}.",
            "", "## Interpretation", "",
            "A=grad L(theta_prev)·u, B=0.5 uᵀH(theta_prev)u, C=L(theta_next)-L(theta_prev).",
            "The integrated term approximates ∫₀¹(1-s)uᵀH(theta_prev+s u)u ds by Simpson quadrature.",
            "Each row uses the same P4-B H1 bank trajectory, ten transitions, frozen encoder, dynamics parameters and checkpoint pair.",
            "The P4-B eigenvalue exists at the successor 10k checkpoint only; F05 labels this timing difference and does not substitute eigenvalue for uᵀHu.",
            "Prediction loss explanation is distinct from held-out control return explanation. Missing return pairs remain null."]
    (output/"research_findings.md").write_text("\n".join(report)+"\n")
    limits=["# Limitations","",
            "- H1 fixed-bank latent MSE is a ten-transition diagnostic; it is not closed-loop return or all-bank generalization.",
            "- Second-order Taylor uses the Hessian at theta_prev. Long milestone displacements can leave substantial higher-order residual.",
            "- Simpson line curvature uses sampled HVPs at s=0, 0.5 and 1; it is an approximation, not an exact integral.",
            "- P4-B maximum eigenvalue is estimated at successor 10k with three Lanczos iterations. It is not the directional curvature at theta_prev.",
            "- Held-out return changes are reported only when both milestone checkpoints have compatible saved control evaluations.",
            "- This module uses saved checkpoints and banks; it performs no adaptation or simulator rollout."]
    (output/"limitations.md").write_text("\n".join(limits)+"\n")
    state=dict(status="PASS" if len(enriched)==len(jobs) else "PARTIAL",completed_jobs=len(enriched),
               pending_jobs=len(jobs)-len(enriched),target_jobs=len(jobs),figure_count=figs,
               heldout_return_pair_count=return_pairs,revision=manifest["revision"],updated_at=time.time())
    atomic_json(output/"state.json",state)
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","status","aggregate"))
    parser.add_argument("--p3-root",type=Path)
    parser.add_argument("--reuse-root",type=Path)
    parser.add_argument("--nominal-checkpoint",type=Path)
    parser.add_argument("--nominal-bank",type=Path)
    parser.add_argument("--shifted-bank",type=Path)
    parser.add_argument("--p4b-geometry",type=Path)
    parser.add_argument("--p4a-control",type=Path)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--missing-list-dir",type=Path,
                        help="For plan: write one rsync --files-from list per P3 stage")
    args=parser.parse_args()
    output=args.output_dir
    if args.action=="status":
        print((output/"state.json").read_text() if (output/"state.json").is_file() else json.dumps({"status":"NOT_STARTED"}))
        return
    if args.action=="aggregate":
        if not args.p4b_geometry or not args.p4a_control:parser.error("aggregate requires P4-B geometry and P4-A control CSV")
        print(json.dumps(aggregate(output,args.p4b_geometry,args.p4a_control),indent=2));return
    required=(args.p3_root,args.reuse_root,args.nominal_checkpoint,args.nominal_bank,args.shifted_bank)
    if any(x is None for x in required):parser.error("plan/run requires P3, reuse, nominal and both bank paths")
    missing=core.missing_snapshot_files(args.p3_root,args.reuse_root)
    if args.missing_list_dir and args.action=="plan":
        args.missing_list_dir.mkdir(parents=True,exist_ok=True)
        for stage,files in missing.items():
            (args.missing_list_dir/(stage+"-missing.txt")).write_text("\n".join(files)+("\n" if files else ""))
    if any(missing.values()):
        detail={stage:len(files) for stage,files in missing.items()}
        if args.action=="plan":
            print(json.dumps(dict(status="MISSING_SNAPSHOTS",missing=detail,
                                  expected_pair_jobs=768,missing_list_dir=str(args.missing_list_dir) if args.missing_list_dir else None),indent=2))
            return
        parser.error(f"Missing representative snapshots: {detail}; run plan --missing-list-dir first")
    jobs=core.plan(*required)
    if args.action=="plan":
        print(json.dumps(dict(pair_jobs=len(jobs),checkpoint_pairs=len(jobs)//2,
                              methods=sorted({r["method"] for r in jobs}),
                              conditions=sorted({r["training_condition"] for r in jobs}),
                              banks=sorted({r["bank_condition"] for r in jobs})),indent=2));return
    if not args.p4b_geometry or not args.p4a_control:parser.error("run requires P4-B geometry and P4-A control CSV")
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip():
        parser.error("Run from a clean, fixed revision")
    if output.exists():
        manifest=json.loads((output/"manifest.json").read_text())
        if manifest["revision"]!=revision or json.loads((output/"jobs.json").read_text())!=jobs:
            parser.error("Existing output has different revision or job identities")
    else:
        output.mkdir(parents=True)
        atomic_json(output/"manifest.json",dict(revision=revision,protocol="directional_H1_P4B_bank_v1",target_jobs=len(jobs),
                    nominal_checkpoint=str(args.nominal_checkpoint.resolve()),p3_root=str(args.p3_root.resolve())))
        atomic_json(output/"jobs.json",jobs)
    started=time.time()
    for index,job in enumerate(jobs,1):
        if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=revision:
            raise RuntimeError("Evaluation code revision changed")
        path=output/"raw"/(job["job_id"]+".json")
        if path.is_file():
            saved=json.loads(path.read_text())
            if saved.get("from_sha256")!=job["from_sha256"] or saved.get("to_sha256")!=job["to_sha256"] or saved.get("bank_sha256")!=job["bank_sha256"] or saved.get("restoration_status")!="PASS":
                raise ValueError(f"Existing result differs: {path}")
            continue
        row=core.measure(job,args.nominal_checkpoint)
        atomic_json(path,row)
        print(f"PASS {index}/{len(jobs)} {job['method']} {job['training_condition']} {job['from_step']}->{job['to_step']} {job['bank_condition']} elapsed={time.time()-started:.1f}s",flush=True)
        if index%12==0:
            atomic_json(output/"state.json",dict(status="RUNNING",completed_jobs=sum((output/"raw"/(x["job_id"]+".json")).is_file() for x in jobs),
                         target_jobs=len(jobs),revision=revision,updated_at=time.time()))
    print(json.dumps(aggregate(output,args.p4b_geometry,args.p4a_control),indent=2),flush=True)


if __name__=="__main__":main()

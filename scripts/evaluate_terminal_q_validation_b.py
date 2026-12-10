#!/usr/bin/env python3
"""Final decision-relevant terminal-Q evaluation on immutable Adam checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tdmpc2"))
sys.path.insert(0,str(ROOT/"scripts"))
from research.dynamics_shift import final_c_value as fc  # noqa: E402
from research.dynamics_shift import final_b_evaluation as fb  # noqa: E402
from research.dynamics_shift import terminal_q_analysis as tq  # noqa: E402
from research.dynamics_shift import tq_decision_core as core  # noqa: E402
from research.dynamics_shift import tq_validation_reference as ref  # noqa: E402
from research.dynamics_shift.checkpoint_control_runner import _state_digest,load_agent  # noqa: E402
from research.dynamics_shift.control_evaluation import evaluate_episode  # noqa: E402
from evaluate_final_b_checkpoints import atomic_json  # noqa: E402
from evaluate_p4a_checkpoints import gpu_available  # noqa: E402


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()


def raw_path(output,kind,identifier):
    return Path(output)/"raw"/kind/(fb.digest(identifier)+".json")


def part_a_path(part_a,label,seed):
    return Path(part_a)/"reference_raw"/(label+f"-seed{seed}.json")


def control_episode(agent,shift,seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    env=ref.environment(shift,seed)
    try:
        agent._prev_mean.zero_()
        with torch.no_grad():
            return evaluate_episode(agent,env,seed=seed,horizon=1000,discount=core.DISCOUNT,
                                    deterministic=True,
                                    observation_adapter=lambda obs:torch.as_tensor(obs,dtype=torch.float32))
    finally:env.close()


def control_record(cell,label,seed,variant,checkpoint_sha,result):
    if int(result["evaluation_seed"])!=seed:
        raise ValueError("Control evaluator returned a different evaluation seed")
    return dict(condition=label,method=cell["method"],
        adaptation_seed=cell["adaptation_seed"],variant=variant,
        checkpoint_sha256=checkpoint_sha,**result)


def evaluate_critic_cell(cell,references,nominal_checkpoint,nominal_agent,*,control_seeds=core.EVAL_SEEDS):
    import torch
    agent=load_agent(cell["checkpoint"],nominal_checkpoint)
    before=_state_digest(agent.model.state_dict())
    label=fb.condition_label(cell["shift"])
    checkpoint_sha=sha(cell["checkpoint"])
    rows=core.model_scores(agent,references,method=cell["method"],condition=label,
                           adaptation_seed=cell["adaptation_seed"],
                           variant="adapted_critic" if cell["method"].startswith("DQ") else "original")
    controls=[]
    intervention_check=None
    if cell["method"].startswith("DQ"):
        adapted_q_sha=_state_digest(agent.model._Qs.state_dict())
        for seed in control_seeds:
            result=control_episode(agent,cell["shift"],seed)
            controls.append(control_record(cell,label,seed,"adapted_critic",checkpoint_sha,result))
        original,non_q=core.replace_planner_critic(agent,nominal_agent)
        nominal_q_sha=_state_digest(agent.model._Qs.state_dict())
        try:
            rows+=core.model_scores(agent,references,method=cell["method"],condition=label,
                                    adaptation_seed=cell["adaptation_seed"],variant="nominal_critic")
            for seed in control_seeds:
                result=control_episode(agent,cell["shift"],seed)
                controls.append(control_record(cell,label,seed,"nominal_critic",checkpoint_sha,result))
        finally:core.restore_planner_critic(agent,original,non_q)
        intervention_check=dict(adapted_q_sha256=adapted_q_sha,
            nominal_q_sha256=nominal_q_sha,
            restored_q_sha256=_state_digest(agent.model._Qs.state_dict()),
            only_online_planner_q_changed=True)
    for row in rows:row["checkpoint_sha256"]=checkpoint_sha
    if _state_digest(agent.model.state_dict())!=before:
        raise AssertionError("Checkpoint changed during critic intervention")
    return dict(status="PASS",run_id=cell["run_id"],checkpoint_sha256=checkpoint_sha,
                rows=rows,control=controls,intervention_check=intervention_check)


def aggregate(output,cells,part_a):
    output=Path(output)
    paths=[raw_path(output,"cells",cell["run_id"]) for cell in cells]
    candidates,metrics,pairs=core.aggregate_candidates(paths,output,temperature=.5)
    controls=[]
    for cell,path in zip(cells,paths):
        if not path.exists():continue
        data=json.loads(path.read_text())
        if data.get("status")!="PASS" or data.get("run_id")!=cell["run_id"]:
            raise ValueError("Candidate raw checkpoint mismatch")
        controls+=data["control"]
    fb.write_csv(output/"critic_intervention_returns.csv",controls)
    control_lookup={(r["condition"],r["method"],r["adaptation_seed"],r["evaluation_seed"],r["variant"]):r
                    for r in controls}
    metric_lookup={(r["condition"],r["bank_seed"],r["method"],r["adaptation_seed"],r["variant"]):r
                   for r in metrics}
    contrast=[]
    for row in pairs:
        key=(row["condition"],row["method"],row["adaptation_seed"],row["bank_seed"])
        adapted=control_lookup.get((*key,"adapted_critic"))
        nominal=control_lookup.get((*key,"nominal_critic"))
        if adapted is None or nominal is None:raise ValueError("Paired critic-only control is missing")
        contrast.append(dict(**row,evaluation_seed=row["bank_seed"],
            nominal_critic_return=float(nominal["episode_return"]),
            adapted_critic_return=float(adapted["episode_return"]),
            delta_j_q=float(adapted["episode_return"])-float(nominal["episode_return"]),
            nominal_critic_discounted_return=float(nominal["discounted_return"]),
            adapted_critic_discounted_return=float(adapted["discounted_return"]),
            finite_candidate_only=True))
    fb.write_csv(output/"paired_intervention_contrasts.csv",contrast)
    counts=dict(target_cells=len(cells),completed_cells=sum(p.is_file() for p in paths),
                candidate_score_rows=len(candidates),candidate_metric_rows=len(metrics),
                intervention_control_rows=len(controls),intervention_pairs=len(contrast),
                part_a_revision=json.loads((part_a/"state.json").read_text())["evaluation_revision"])
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","status","aggregate","render"))
    for name in ("p3-root","reuse-root","nominal-checkpoint","shifted-bank","part-a","output-dir"):
        parser.add_argument("--"+name,type=Path,required=name=="output-dir")
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--min-free-mib",type=int,default=12000)
    parser.add_argument("--max-util",type=int,default=90)
    args=parser.parse_args();output=args.output_dir.resolve()
    if args.action=="status":
        print((output/"state.json").read_text() if (output/"state.json").is_file()
              else json.dumps({"status":"NOT_STARTED"}));return
    if args.action=="render":
        from research.dynamics_shift.tq_decision_figures import render
        print(json.dumps(dict(figures=len(render(output,args.part_a))),indent=2));return
    if not all((args.p3_root,args.reuse_root,args.nominal_checkpoint,args.shifted_bank,args.part_a)):
        parser.error("Provide P3/reuse/nominal/shifted bank/Part A paths")
    cells,banks,queue,nominal_sha=tq.select_cells(args.p3_root,args.reuse_root,
                                                   args.nominal_checkpoint,args.shifted_bank)
    part_a=args.part_a.resolve()
    a_state=json.loads((part_a/"state.json").read_text())
    a_manifest=json.loads((part_a/"manifest.json").read_text())
    if (a_state.get("status")!="PASS" or a_state.get("completed_cells")!=131 or
        a_manifest.get("nominal_sha256")!=nominal_sha or
        a_manifest.get("p3_revision")!=queue["revision"]):
        raise ValueError("Completed Part A does not match this checkpoint cohort")
    config=json.loads((args.nominal_checkpoint/"metadata.json").read_text())["config"]
    if (int(config["horizon"])!=3 or int(config["num_samples"])<core.CANDIDATES or
        not 0<core.CANDIDATES<=int(config["num_elites"])):
        raise ValueError("Saved planner candidate protocol differs")
    sources=[ROOT/"scripts/evaluate_terminal_q_validation_b.py",
             ROOT/"tdmpc2/research/dynamics_shift/tq_decision_core.py",
             ROOT/"tdmpc2/research/dynamics_shift/tq_decision_figures.py",
             ROOT/"tdmpc2/research/dynamics_shift/tq_validation_reference.py",
             ROOT/"tdmpc2/tdmpc2.py"]
    protocol=dict(schema_version=1,part_a_revision=a_state["evaluation_revision"],
        nominal_sha256=nominal_sha,p3_revision=queue["revision"],
        conditions=[fb.condition_label(s) for s in banks],
        evaluation_seeds=list(core.EVAL_SEEDS),adaptation_seeds=[42000001,42000002,42000003],
        candidate_count=core.CANDIDATES,reference_repetitions=core.REPETITIONS,
        candidate_sources="one_recorded_frozen_MPC_prefix_one_frozen_prior_six_clipped_Gaussian",
        gaussian_std=float(config["max_std"]),mppi_temperature=float(config["temperature"]),
        actual_planner_samples=int(config["num_samples"]),actual_planner_elites=int(config["num_elites"]),
        actual_planner_iterations=int(config["iterations"]),
        candidate_semantics="single_common_first_iteration_subset_not_actual_MPPI",
        terminal_action="frozen_prior_at_true_terminal_fixed_across_methods",
        continuation_policy="frozen_stochastic_policy_prior",
        closed_loop_policy="actual_checkpoint_MPPI_eval_mode_true",
        hypothesis_rules=dict(
            H1="shifted_Frozen_B_MAE_above_nominal_in_at_least_8_of_10_conditions",
            H2="same_state_mean_absolute_value_change_above_1e-6_in_all_10_conditions",
            H3="DQ_true_latent_Q_MAE_above_nominal_Frozen_B_MAE_in_at_least_45_of_60_cells",
            H4="critic_only_condition_cluster_mean_return_CI_excludes_zero_and_within_condition_Spearman_B_and_regret_vs_return_both_below_minus_0p3"),
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in sources})
    if args.action=="plan":
        print(json.dumps(dict(checkpoint_cells=len(cells),reference_states=30,
            candidate_references=30*core.CANDIDATES,part_a_reused=30,
            new_reference_continuations=30*(core.CANDIDATES-1)*core.REPETITIONS,
            candidate_score_rows=(len(cells)+60)*3*core.CANDIDATES,
            intervention_control_episodes=60*3*2,protocol=protocol),indent=2));return
    if args.action=="run":
        if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(args.gpu):
            parser.error("CUDA_VISIBLE_DEVICES must equal --gpu")
        if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip():
            parser.error("Run from a clean fixed revision")
        protocol["evaluation_revision"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    manifest=output/"manifest.json"
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if saved!=dict(protocol,evaluation_revision=saved["evaluation_revision"]):
            raise ValueError("Part B protocol changed; use another output directory")
        revision=saved["evaluation_revision"]
    elif args.action=="run":
        output.mkdir(parents=True,exist_ok=True);atomic_json(manifest,protocol)
        revision=protocol["evaluation_revision"]
    else:raise FileNotFoundError("Part B manifest missing")
    if args.action=="aggregate":
        print(json.dumps(aggregate(output,cells,part_a),indent=2));return
    lock=(output/"launcher.lock").open("a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:parser.error("Another Part B process holds the lock")
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    started=time.time()
    def verify_source():
        if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=revision:
            raise RuntimeError("Evaluation revision changed")
        if any(sha(p)!=protocol["source_hashes"][str(p.relative_to(ROOT))] for p in sources):
            raise RuntimeError("Evaluation source changed")
    def wait_gpu():
        while True:
            ready,free,util=gpu_available(args.gpu,args.min_free_mib,args.max_util)
            if ready:return
            atomic_json(output/"state.json",dict(status="WAIT_GPU",free_mib=free,
                                                   utilization_percent=util))
            time.sleep(60)
    verify_source();wait_gpu()
    nominal_agent=load_agent(args.nominal_checkpoint/"model.pt",args.nominal_checkpoint)
    reference_index=[];reference_lookup={}
    for shift,bank_rows in banks.items():
        label=fb.condition_label(shift)
        for record in bank_rows:
            if record["seed"] not in core.EVAL_SEEDS:continue
            verify_source();wait_gpu()
            seed=record["seed"]
            bank=fc.load_bank(args.shifted_bank,record)
            a_reference=json.loads(part_a_path(part_a,label,seed).read_text())
            if a_reference["source_bank_sha256"]!=record["sha256"]:
                raise ValueError("Part A shared reference bank hash differs")
            identifier=(label,seed)
            path=raw_path(output,"references",identifier)
            actions=core.candidate_actions(nominal_agent,bank["observations"][0],
                bank["actions"],label,seed)
            if path.exists():
                data=json.loads(path.read_text())
                if data.get("source_bank_sha256")!=record["sha256"] or len(data.get("rows",[]))!=core.CANDIDATES:
                    raise ValueError("Candidate reference provenance differs")
                items=data["rows"]
                if (len({item.get("reset_state_sha256") for item in items})!=1 or
                    len({item.get("reset_rng_sha256") for item in items})!=1):
                    raise ValueError("Cached candidate initial MuJoCo states differ")
            else:
                items=[]
                for candidate_id,candidate in enumerate(actions):
                    item=core.reference_candidate(shift,label,seed,candidate_id,candidate,
                        nominal_agent.model,bank["observations"][0],
                        part_a=a_reference if candidate_id==0 else None,
                        expected_reset_state_sha256=(items[0]["reset_state_sha256"] if items else None),
                        expected_rng_sha256=(items[0]["reset_rng_sha256"] if items else None))
                    items.append(item)
                atomic_json(path,dict(status="PASS",condition=label,bank_seed=seed,
                    source_bank_sha256=record["sha256"],rows=items))
                print(f"PASS reference {label} seed={seed} candidates={len(items)}",flush=True)
            reference_index+=items
            reference_lookup[identifier]=items
    fb.write_csv(output/"reference_candidate_index.csv",[
        {k:v for k,v in item.items() if k not in ("actions","initial_observation",
            "terminal_observation","terminal_action","reference_return_samples")}
        for item in reference_index])
    for index,cell in enumerate(cells,1):
        verify_source();wait_gpu()
        path=raw_path(output,"cells",cell["run_id"])
        if path.exists():
            data=json.loads(path.read_text())
            if data.get("status")!="PASS" or data.get("checkpoint_sha256")!=sha(cell["checkpoint"]):
                raise ValueError("Existing candidate checkpoint result differs")
            continue
        label=fb.condition_label(cell["shift"])
        refs=[item for seed in core.EVAL_SEEDS for item in reference_lookup[(label,seed)]]
        atomic_json(output/"state.json",dict(status="RUNNING",completed_cells=index-1,
            target_cells=len(cells),active_run=cell["run_id"],elapsed_seconds=time.time()-started))
        data=evaluate_critic_cell(cell,refs,args.nominal_checkpoint,nominal_agent)
        atomic_json(path,data)
        print(f"PASS cell {index}/{len(cells)} {cell['run_id']}",flush=True)
        if index%10==0:print(json.dumps(aggregate(output,cells,part_a)),flush=True)
    counts=aggregate(output,cells,part_a)
    if (counts["completed_cells"],counts["candidate_score_rows"],counts["candidate_metric_rows"],
        counts["intervention_control_rows"],counts["intervention_pairs"])!=(130,4560,570,360,180):
        raise ValueError(f"Final Part B coverage differs: {counts}")
    from research.dynamics_shift.tq_decision_figures import render
    counts["figure_count"]=len(render(output,part_a))
    atomic_json(output/"state.json",dict(status="PASS",evaluation_revision=revision,
                                           elapsed_seconds=time.time()-started,**counts))
    print(json.dumps(counts,indent=2),flush=True)


if __name__=="__main__":main()

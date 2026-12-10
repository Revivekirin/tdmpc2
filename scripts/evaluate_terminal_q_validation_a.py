#!/usr/bin/env python3
"""Final nominal and policy-prior terminal-Q validation on immutable checkpoints."""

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
from research.dynamics_shift import terminal_q_analysis as tq  # noqa: E402
from research.dynamics_shift import tq_validation_metrics as metrics  # noqa: E402
from research.dynamics_shift import tq_validation_reference as ref  # noqa: E402
from research.dynamics_shift.checkpoint_control_runner import load_agent  # noqa: E402
from evaluate_final_b_checkpoints import atomic_json  # noqa: E402
from evaluate_p4a_checkpoints import gpu_available  # noqa: E402


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def raw_path(output,cell):
    return Path(output)/"raw"/(fb.digest(cell["run_id"])+".json")


def reference_path(output,label,seed):
    return Path(output)/"reference_raw"/(label+f"-seed{seed}.json")


def bank_record(path,seed):
    return dict(file=Path(path).name,sha256=sha(path),seed=seed,
                condition=dict(schedule="nominal",parameter="torso_mass",severity=1.0),
                source="nominal_frozen_closed_loop_MPC")


def flatten_reference(references):
    rows=[]
    for label,items in references.items():
        for item in items:
            for r in item["repetitions"]:
                for branch in ("shifted","nominal"):
                    if r[branch] is None:continue
                    rows.append(dict(condition=label,bank_seed=item["bank_seed"],repetition=r["repetition"],
                                     branch=branch,policy="frozen_stochastic_policy_prior",
                                     source_bank_sha256=item["source_bank_sha256"],
                                     state_compatibility=(r["state_check"] or {}).get("state_compatibility","OWN_NOMINAL"),
                                     terminal_action=json.dumps(item["terminal_action"]),
                                     continuation_return=r[branch]["return_sample"],
                                     continuation_steps=r[branch]["steps"],
                                     first_reward=r[branch]["first_reward"],
                                     first_terminated=r[branch]["first_terminated"],
                                     terminated=r[branch]["terminated"],truncated=r[branch]["truncated"]))
    return rows


def controlled_rows(references,nominal_agent):
    import torch
    rows=[]
    with torch.no_grad():
        for label,items in references.items():
            if label=="nominal":continue
            for item in items:
                seed=item["bank_seed"]
                device=nominal_agent.device
                obs=torch.as_tensor(item["terminal_observation"],device=device,dtype=torch.float32).reshape(1,-1)
                act=torch.as_tensor(item["terminal_action"],device=device,dtype=torch.float32).reshape(1,-1)
                z=nominal_agent.model.encode(obs,None)
                heads=metrics.heads_for_seed(device,nominal_agent.cfg.num_q,seed)
                q=float(metrics.q_value(nominal_agent.model,nominal_agent.cfg,z,act,heads,
                                        aggregation="min").reshape(-1)[0])
                for record in item["repetitions"]:
                    check=record["state_check"]
                    if check is None or check["state_compatibility"]!="PASS":
                        raise ValueError("Same-terminal state intervention was not verified")
                    nominal=float(record["nominal"]["return_sample"])
                    shifted=float(record["shifted"]["return_sample"])
                    delta=shifted-nominal
                    epsilon_nom=q-nominal;epsilon_shift=q-shifted
                    if not __import__("math").isclose(epsilon_shift,epsilon_nom-delta,
                                                      rel_tol=1e-10,abs_tol=1e-7):
                        raise AssertionError("Controlled signed-error identity failed")
                    rows.append(dict(condition=label,bank_seed=seed,repetition=record["repetition"],
                                     comparison_semantics="same_full_simulator_terminal_state_and_initial_action",
                                     simulator_state_sha256=check["state_sha256"],
                                     physical_nominal=record["nominal_physical_readback"],
                                     physical_shifted=record["shifted_physical_readback"],
                                     q_frozen_true_latent_min=q,q_nominal_reference=nominal,
                                     q_shifted_reference=shifted,delta_q_shift=delta,
                                     epsilon_nominal_signed=epsilon_nom,
                                     epsilon_shifted_signed=epsilon_shift,
                                     absolute_error_change=abs(epsilon_shift)-abs(epsilon_nom),
                                     identity_residual=epsilon_shift-(epsilon_nom-delta)))
    return rows


def make_nominal_mpc_baseline(nominal_agent,nominal_banks,nominal_records,nominal_checkpoint):
    references=tq.make_reference(nominal_records,nominal_banks)
    cell=dict(checkpoint=Path(nominal_checkpoint)/"model.pt",method="Frozen")
    result=tq.evaluate_cell(cell,nominal_records,nominal_banks,references,nominal_checkpoint)
    return [mpc_baseline_row(r,"nominal") for r in result["rows"]]


def mpc_baseline_row(row,condition):
    return dict(condition=condition,reference_policy="frozen_closed_loop_MPC",method="Frozen",
                adaptation_seed=0,bank_seed=int(row["bank_seed"]),
                reference_repetitions=1,reference_return_mean=float(row["q_reference"]),
                reference_return_sd=0.,q_imagined=float(row["q_imagined"]),
                q_true_latent=float(row["q_true_latent"]),
                a_dynamics_induced=float(row["a_dynamics_induced"]),
                b_intrinsic_critic=float(row["b_intrinsic_critic"]),
                c_total_error=float(row["c_total_terminal_q"]))


def prior_baseline_row(row):
    return dict(condition=row["condition"],reference_policy="frozen_stochastic_policy_prior",
                method="Frozen",adaptation_seed=0,bank_seed=int(row["bank_seed"]),
                reference_repetitions=int(row["reference_repetitions"]),
                reference_return_mean=float(row["reference_return_mean"]),
                reference_return_sd=float(row["reference_return_sd"]),
                q_imagined=float(row["q_imagined_min"]),
                q_true_latent=float(row["q_true_latent_min"]),
                a_dynamics_induced=float(row["a_dynamics_induced"]),
                b_intrinsic_critic=float(row["b_intrinsic_critic"]),
                c_total_error=float(row["c_total_error"]))


def critic_semantics(config,tau):
    return ("# Verified critic and reference semantics\n\n"
        f"- Planner horizon: {config['planning_horizon']}; discount: {config['discount']}; "
        f"two-hot bins: {config['num_bins']}; Q heads: {config['num_q']}.\n"
        "- Critic target policy: stochastic frozen policy prior sampled at the encoded real successor. "
        "The same frozen policy prior is used for all Monte Carlo continuations.\n"
        "- TD target: decoded minimum of two sampled target-Q heads, plus observed reward, "
        "with a termination mask. Truncation does not set the termination mask.\n"
        f"- Target-Q EMA: target parameters are moved toward online Q with lerp coefficient tau={tau:g} "
        "after optimizer updates.\n"
        "- Planner terminal action: stochastic policy-prior sample at imagined terminal latent; "
        "planner terminal Q is the decoded average of two sampled online heads. "
        "The validation fixes one policy-prior terminal action sampled at the true latent "
        "for all checkpoints and Monte Carlo repetitions.\n"
        "- Model reward and Q categorical outputs are decoded with two_hot_inv. "
        f"The policy-prior training entropy coefficient is {config['entropy_coef']:g}; "
        "there is no explicit entropy bonus in the critic TD target or reported simulator return.\n"
        "- The policy-prior Monte Carlo reference matches the action policy, initial action, "
        "discount and termination convention. It differs from the TD target's target-network "
        "bootstrap, minimum-of-two-head estimator and infinite-horizon interpretation. "
        "Observed returns stop at the 1000-step time limit without a tail estimate.\n"
        "- The Frozen-MPC continuation uses a separate closed-loop planner and is never "
        "pooled with the matched-policy Monte Carlo reference.\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","status","aggregate","render"))
    for name in ("p3-root","reuse-root","nominal-checkpoint","shifted-bank","old-terminal-q","output-dir"):
        parser.add_argument("--"+name,type=Path,required=name=="output-dir")
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--min-free-mib",type=int,default=12000)
    parser.add_argument("--max-util",type=int,default=90)
    args=parser.parse_args();output=args.output_dir.resolve()
    if args.action=="status":
        print((output/"state.json").read_text() if (output/"state.json").exists()
              else json.dumps({"status":"NOT_STARTED"}));return
    if args.action=="render":
        from research.dynamics_shift.tq_validation_figures import render
        print(json.dumps(dict(figures=render(output)),indent=2));return
    if not all((args.p3_root,args.reuse_root,args.nominal_checkpoint,args.shifted_bank,args.old_terminal_q)):
        parser.error("Provide P3/reuse/nominal/shifted-bank/old-terminal-q paths")
    cells,banks,queue,nominal_sha=tq.select_cells(args.p3_root,args.reuse_root,
                                                   args.nominal_checkpoint,args.shifted_bank)
    old_state=json.loads((args.old_terminal_q/"state.json").read_text())
    if old_state.get("status")!="PASS" or old_state.get("signed_rows")!=2600:
        raise ValueError("Previous terminal-Q evaluation is incomplete")
    old_rows=metrics.read_csv(args.old_terminal_q/"signed_error_decomposition.csv")
    if len(old_rows)!=2600:raise ValueError("Previous terminal-Q signed rows differ")
    config=tq.audit_planner_config(args.nominal_checkpoint)
    tau=float(json.loads((args.nominal_checkpoint/"metadata.json").read_text())["config"]["tau"])
    paths=[ROOT/"scripts/evaluate_terminal_q_validation_a.py",
           ROOT/"tdmpc2/research/dynamics_shift/tq_validation_reference.py",
           ROOT/"tdmpc2/research/dynamics_shift/tq_validation_metrics.py",
           ROOT/"tdmpc2/research/dynamics_shift/tq_validation_figures.py",
           ROOT/"tdmpc2/research/dynamics_shift/terminal_q_analysis.py",
           ROOT/"tdmpc2/tdmpc2.py",ROOT/"tdmpc2/common/world_model.py"]
    protocol=dict(schema_version=1,objective="final_terminal_q_validation_a",
                  evaluation_cells=131,shifted_cells=130,nominal_cells=1,
                  conditions=[fb.condition_label(s) for s in banks],
                  adaptation_seeds=[42000001,42000002,42000003],
                  evaluation_seeds=list(ref.EVAL_SEEDS),mc_repetitions=ref.REPETITIONS,
                  reference_horizon=ref.EPISODE_HORIZON,planning_horizon=ref.HORIZON,
                  discount=ref.DISCOUNT,nominal_sha256=nominal_sha,p3_revision=queue["revision"],
                  old_terminal_revision=old_state["evaluation_revision"],
                  old_terminal_signed_sha256=sha(args.old_terminal_q/"signed_error_decomposition.csv"),
                  shifted_bank_identity={fb.condition_label(s):fb.digest([r["sha256"] for r in records])
                                         for s,records in banks.items()},
                  planner_config=config,target_q_ema_tau=tau,
                  reference_policy="frozen_stochastic_policy_prior",
                  terminal_action="frozen_prior_sample_at_true_terminal_latent_fixed_across_methods",
                  controlled_shift="verified_same_MuJoCo_integration_state",
                  value_semantics="finite_observed_to_1000_step_truncation_no_entropy_term",
                  source_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths})
    if args.action=="plan":
        print(json.dumps(dict(target_cells=131,reference_conditions=11,
                              unique_reference_states=33,mc_repetitions=4,
                              controlled_shift_pairs=120,critic_rows=393,
                              reused_shifted_mpc_rows=60,protocol=protocol),indent=2));return
    if args.action=="run":
        if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(args.gpu):
            parser.error("CUDA_VISIBLE_DEVICES must match --gpu")
        if subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True).strip():
            parser.error("Run from a clean fixed evaluation revision")
        protocol["evaluation_revision"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    manifest=output/"manifest.json"
    if manifest.exists():
        previous=json.loads(manifest.read_text())
        if previous!=dict(protocol,evaluation_revision=previous.get("evaluation_revision")):
            raise ValueError("Protocol changed; use new output directory")
        revision=previous["evaluation_revision"]
    elif args.action=="run":
        output.mkdir(parents=True,exist_ok=True);atomic_json(manifest,protocol)
        (output/"critic_semantics.md").write_text(critic_semantics(config,tau))
        revision=protocol["evaluation_revision"]
    else:raise FileNotFoundError("No validation manifest")
    if args.action=="aggregate":
        rows=metrics.read_csv(output/"nominal_q_baseline.csv")
        controlled=metrics.read_csv(output/"controlled_dynamics_value_shift.csv")
        counts=metrics.aggregate(output,cells+[dict(run_id="nominal/frozen",method="Frozen",shift=None,
                                                adaptation_seed=0)],raw_path,rows,[],controlled)
        print(json.dumps(counts,indent=2));return
    lock=(output/"launcher.lock").open("a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:parser.error("Another validation run holds the lock")
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    started=time.time()
    def check_revision():
        if subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()!=revision:
            raise RuntimeError("Revision changed during evaluation")
        if any(sha(p)!=protocol["source_hashes"][str(p.relative_to(ROOT))] for p in paths):
            raise RuntimeError("Evaluation source changed")
    def wait_gpu():
        while True:
            ready,free,util=gpu_available(args.gpu,args.min_free_mib,args.max_util)
            if ready:return
            atomic_json(output/"state.json",dict(status="WAIT_GPU",gpu=args.gpu,free_mib=free,
                                                  utilization_percent=util))
            time.sleep(60)
    wait_gpu();check_revision()
    nominal_agent=load_agent(args.nominal_checkpoint/"model.pt",args.nominal_checkpoint)
    nominal_records=[];nominal_banks=[]
    bank_dir=output/"nominal_bank";bank_dir.mkdir(parents=True,exist_ok=True)
    for seed in ref.EVAL_SEEDS:
        path=bank_dir/f"nominal-seed{seed}.npz"
        if not path.exists():
            bank=ref.nominal_mpc_bank(nominal_agent,seed)
            import numpy as np
            np.savez_compressed(path,observations=bank["observations"],
                                actions=bank["actions"],rewards=bank["rewards"])
            print(f"PASS nominal MPC bank seed={seed} steps={len(bank['actions'])}",flush=True)
        record=bank_record(path,seed)
        nominal_records.append(record)
        nominal_banks.append(dict(fc.load_bank(bank_dir,record),file=path.name))
    (output/"nominal_bank_index.json").write_text(json.dumps(nominal_records,indent=2))
    references={}
    conditions=[(None,"nominal",nominal_records,nominal_banks)]
    for shift,records in banks.items():
        chosen=[r for r in records if r["seed"] in ref.EVAL_SEEDS]
        if len(chosen)!=3:raise ValueError("Shifted reference seed coverage differs")
        conditions.append((shift,fb.condition_label(shift),chosen,
                           [dict(fc.load_bank(args.shifted_bank,r),file=r["file"]) for r in chosen]))
    for shift,label,records,data in conditions:
        references[label]=[]
        for record,bank in zip(records,data):
            check_revision();wait_gpu()
            source=reference_path(output,label,record["seed"])
            if source.is_file():
                item=json.loads(source.read_text())
                if item.get("source_bank_sha256")!=record["sha256"] or len(item.get("repetitions",[]))!=ref.REPETITIONS:
                    raise ValueError("Incompatible existing reference")
            else:
                try:
                    repetitions=ref.generate_condition_reference(shift,bank,nominal_agent.model,
                                                                  record["seed"])
                except (ValueError,AssertionError) as error:
                    atomic_json(output/"state.json",dict(status="BLOCKED_STATE_REFERENCE",
                        condition=label,bank_seed=record["seed"],reason=str(error)))
                    raise
                item=dict(condition=label,bank_seed=record["seed"],
                          source_bank_sha256=record["sha256"],
                          terminal_observation=repetitions[0]["terminal_observation"],
                          terminal_action=repetitions[0]["terminal_action"],
                          repetitions=repetitions)
                atomic_json(source,item)
                print(f"PASS reference {label} seed={record['seed']} repetitions={len(repetitions)}",flush=True)
            references[label].append(item)
    flat=flatten_reference(references)
    fb.write_csv(output/"matched_policy_reference.csv",flat)
    controlled=controlled_rows(references,nominal_agent)
    fb.write_csv(output/"controlled_dynamics_value_shift.csv",controlled)
    nominal_mpc=make_nominal_mpc_baseline(nominal_agent,nominal_banks,nominal_records,args.nominal_checkpoint)
    shifted_mpc=[mpc_baseline_row(r,r["condition"]) for r in old_rows
                 if r["method"]=="Frozen" and int(r["bank_seed"]) in ref.EVAL_SEEDS]
    if len(shifted_mpc)!=30:raise ValueError("Previous shifted Frozen-MPC coverage differs")
    all_cells=cells+[dict(run_id="nominal/frozen",method="Frozen",shift=None,adaptation_seed=0,
                          checkpoint=args.nominal_checkpoint/"model.pt")]
    banks_by_condition={label:data for _,label,_,data in conditions}
    for index,cell in enumerate(all_cells,1):
        check_revision();wait_gpu()
        label="nominal" if cell["shift"] is None else fb.condition_label(cell["shift"])
        source=raw_path(output,cell);snap=sha(cell["checkpoint"])
        if source.is_file():
            old=json.loads(source.read_text())
            if old.get("run_id")!=cell["run_id"] or old.get("snapshot_sha256")!=snap or old.get("status")!="PASS":
                raise ValueError("Incompatible existing Q result")
            continue
        rows=metrics.evaluate_cell(cell,references[label],banks_by_condition[label],
                                   args.nominal_checkpoint,nominal_agent)
        atomic_json(source,dict(status="PASS",run_id=cell["run_id"],snapshot_sha256=snap,rows=rows))
        print(f"PASS critic {index}/{len(all_cells)} {cell['run_id']}",flush=True)
        if index%10==0:
            print(json.dumps(metrics.aggregate(output,all_cells,raw_path,nominal_mpc,
                                               shifted_mpc,controlled)),flush=True)
    critic_rows=[r for c in all_cells for r in json.loads(raw_path(output,c).read_text())["rows"]]
    prior_baseline=[prior_baseline_row(r) for r in critic_rows if r["method"]=="Frozen"]
    nominal_baseline=nominal_mpc+shifted_mpc+prior_baseline
    counts=metrics.aggregate(output,all_cells,raw_path,nominal_baseline,shifted_mpc,controlled)
    if (counts["completed_cells"],counts["critic_rows"],counts["paired_rows"],
        counts["frozen_pair_rows"],len(flat),len(controlled))!=(131,393,60,60,252,120):
        raise ValueError(f"Final validation coverage differs: {counts}, ref={len(flat)}")
    from research.dynamics_shift.tq_validation_figures import render
    counts["figure_count"]=len(render(output))
    atomic_json(output/"state.json",dict(status="PASS",evaluation_revision=revision,
                **counts,reference_rows=len(flat),elapsed_seconds=time.time()-started))
    print(json.dumps(counts,indent=2),flush=True)


if __name__=="__main__":main()

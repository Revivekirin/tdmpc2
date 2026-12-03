#!/usr/bin/env python3
"""P1: bounded 50-update fixed-replay Adam/SAM predictor experiment."""
import argparse
import csv
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))


def rows_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)


def render_figures(output, trajectories, milestones, arms=None):
    """Render completed numeric records; works for a fresh or interrupted run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from research.dynamics_shift.fixed_replay_trajectory import RADII
    arms = arms or (("adam",) + tuple(f"sam_{r:g}" for r in RADII))

    for filename, kind, fields, title in (
        ("updates.png", trajectories,
         ("raw_gradient_norm", "sam_second_gradient_norm", "displacement_norm", "update_cosine"),
         "Parameter geometry"),
        ("training_loss.png", trajectories, ("training_batch_loss",), "Fixed replay training loss"),
        ("losses.png", milestones,
         ("nominal_h1", "shifted_h1", "nominal_h3", "shifted_h3"), "Held-out latent MSE"),
        ("curvature.png", milestones,
         ("directional_curvature", "eigenspace_alignment"), "Development geometry"),
    ):
        fig, axes = plt.subplots(len(fields), 1, figsize=(8, 3 * len(fields)), sharex=True)
        if len(fields) == 1:
            axes = [axes]
        for ax, field in zip(axes, fields):
            for arm in arms:
                items = [row for row in kind if row["arm"] == arm and row.get(field) not in (None, "")]
                ax.plot([int(row["step"]) for row in items],
                        [float(row[field]) for row in items], marker="o", label=arm)
            ax.set_ylabel(field)
            ax.grid(alpha=.2)
            ax.legend()
        axes[-1].set_xlabel("Fixed-replay update")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def render_sweep_gap(output, milestones, arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for arm in arms:
        rows = [row for row in milestones if row["arm"] == arm]
        ax.plot([int(row["step"]) for row in rows],
                [float(row["adam_parameter_gap"]) for row in rows], "o-", label=arm)
    ax.set(xlabel="Fixed-replay update", ylabel="Predictor parameter gap from stored Adam (L2)")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(output / "adam_parameter_gap.png", dpi=160)
    plt.close(fig)


def render_existing(output):
    """Repair figures from a fully recorded run without repeating updates."""
    from research.dynamics_shift.checkpoints import file_sha256
    from research.dynamics_shift.fixed_replay_trajectory import MILESTONES, RADII
    from research.dynamics_shift.fixed_replay_trajectory import load_reference_trajectory

    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("selected_radius") is None or manifest.get("tape_sha256") is None:
        raise ValueError("Run did not finish radius selection")
    if file_sha256(output / "minibatch_tape.npy") != manifest["tape_file_sha256"]:
        raise ValueError("Saved minibatch tape hash differs")
    with (output / "updates.csv").open(newline="") as stream:
        trajectories = list(csv.DictReader(stream))
    with (output / "milestones.csv").open(newline="") as stream:
        milestones = list(csv.DictReader(stream))
    sweep = "reference_p1" in manifest
    arms = tuple(manifest["completed_arms"]) if sweep else \
           ("adam",) + tuple(f"sam_{r:g}" for r in RADII)
    if len(trajectories) != 50 * len(arms) or len(milestones) != len(MILESTONES) * len(arms):
        raise ValueError("Incomplete 50-step run records")
    for arm in arms:
        updates = [row for row in trajectories if row["arm"] == arm]
        checkpoints = [row for row in milestones if row["arm"] == arm]
        if [int(row["step"]) for row in updates] != list(range(1, 51)) or \
                [int(row["step"]) for row in checkpoints] != list(MILESTONES) or \
                any(int(row["optimizer_steps"]) != int(row["step"]) for row in updates):
            raise ValueError(f"Incomplete or reordered arm: {arm}")
        for step in MILESTONES:
            if not (output / f"snapshot-{arm}-{step:02d}.pt").is_file():
                raise ValueError(f"Missing predictor/optimizer snapshot: {arm} {step}")
    manifest["status"] = "RUNNING"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    new_milestones = milestones
    if sweep:
        reference_path = Path(manifest["reference_p1"])
        if file_sha256(reference_path/"manifest.json") != manifest["reference_manifest_sha256"]:
            raise ValueError("Reference P1 manifest changed")
        _, _, old_updates, old_milestones = load_reference_trajectory(reference_path)
        trajectories += [row for row in old_updates if row["arm"]=="adam"]
        milestones += [row for row in old_milestones if row["arm"]=="adam"]
    render_figures(output, trajectories, milestones, arms=(("adam",)+arms if sweep else arms))
    if sweep:
        render_sweep_gap(output, new_milestones, arms)
    manifest["figure_sha256"] = {name: file_sha256(output / name) for name in
                                 (("updates.png", "training_loss.png", "losses.png", "curvature.png",
                                   "adam_parameter_gap.png") if sweep else
                                  ("updates.png", "training_loss.png", "losses.png", "curvature.png"))}
    manifest["status"] = "PASS"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nominal", type=Path)
    p.add_argument("--fixed-run", type=Path)
    p.add_argument("--physical-root", type=Path)
    p.add_argument("--heldout-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--render-existing", action="store_true",
                   help="finish plots from verified CSV and snapshots without rerunning updates")
    p.add_argument("--reference-p1", type=Path,
                   help="completed original P1 run; execute only new SAM radii in a new output")
    p.add_argument("--additional-radii", type=float, nargs="+",
                   help="ascending raw Euclidean radii; defaults to 0.01 0.03 0.1 0.3")
    p.add_argument("--stop-degradation", type=float, default=.05,
                   help="stop before the next radius after >5%% development H1 degradation vs Adam")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--lanczos-iterations", type=int, default=12)
    args = p.parse_args(argv)
    if args.render_existing:
        render_existing(args.output)
        return
    if any(getattr(args, name) is None for name in ("nominal", "fixed_run", "physical_root", "heldout_root")):
        p.error("Nominal checkpoint, fixed run, physical root and held-out root are required")
    if args.output.exists() or args.lanczos_iterations < 2:
        p.error("Output must be new and Lanczos iterations >= 2")
    import numpy as np
    import torch
    from research.dynamics_shift.checkpoints import file_sha256, load_checkpoint, model_hashes
    from research.dynamics_shift.composer import CheckpointComposer
    from research.dynamics_shift.fixed_replay_trajectory import (ADDITIONAL_RADII, MILESTONES, RADII,
        development_stop_reason, load_fixed_stream, load_predictor_snapshot, load_reference_trajectory,
        minibatch_tape, predictor_vector, select_radius, validate_bank_partition, vector_cosine)
    from research.dynamics_shift.gradient_curvature import ParameterLayout, gradient, hvp, lanczos_extremes
    from research.dynamics_shift.predictor_update import predictor_step
    from research.dynamics_shift.update_geometry import encoded_batch, fresh_adam, predictor_loss, prepare_predictor
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    reference = None
    if args.reference_p1 is not None:
        reference = load_reference_trajectory(args.reference_p1)
        radii = tuple(args.additional_radii or ADDITIONAL_RADII)
        if not radii or any(not np.isfinite(r) or r <= max(RADII) for r in radii) or \
                tuple(sorted(set(radii))) != radii or not 0 < args.stop_degradation < 1:
            p.error("Additional radii must be unique, ascending and larger than historical P1 radii")
        if args.output.resolve() == args.reference_p1.resolve():
            p.error("Sweep output must differ from the completed reference P1 run")
    elif args.additional_radii is not None:
        p.error("Additional radii require --reference-p1")
    else:
        radii = RADII
    torch.manual_seed(42000001)
    started = time.perf_counter()
    loaded = load_checkpoint(args.nominal, expected_task="nsgym-halfcheetah", expected_action_dim=6)
    (obs, actions, next_obs), train_hashes = load_fixed_stream(
        args.fixed_run, expected_checkpoint_sha256=loaded.descriptor.source_sha256)
    tape, tape_hash = minibatch_tape(len(actions))
    if reference is not None:
        reference_manifest, reference_tape, reference_updates, reference_milestones = reference
        if loaded.descriptor.source_sha256 != reference_manifest["checkpoint_sha256"] or \
                train_hashes != reference_manifest["train_file_sha256"] or \
                not np.array_equal(tape, reference_tape) or tape_hash != reference_manifest["tape_sha256"]:
            raise ValueError("Sweep checkpoint, training stream or batch tape differs from P1")
    physical_index = json.loads((args.physical_root / "dataset_index.json").read_text())
    frozen_index = json.loads((args.heldout_root / "dataset_index.json").read_text())
    dev, held = [], []
    for seed in (41000002, 41000003):
        for severity, label in ((1., "nominal"), (2., "shifted")):
            entries = [e for e in physical_index if e["seed"] == seed and e["source_step"] == 0
                       and e["condition"] == dict(family="damping", parameter="bthigh_damping",
                                                  severity=severity, schedule="fixed")]
            if len(entries) != 1 or entries[0]["source"] != "nominal_primary_policy":
                raise ValueError("Development bank protocol differs")
            e = entries[0]; dev.append((seed, label, e["sha256"], args.physical_root/e["file"]))
    for seed in range(43000012, 43000017):
        for number, severity, label in ((2, 1., "nominal"), (5, 2., "shifted")):
            filename = f"condition-{number:02d}-seed-{seed}.npz"
            entries = [e for e in frozen_index if e["file"] == filename]
            if len(entries) != 1 or entries[0]["seed"] != seed or entries[0]["source"] != "closed_loop_frozen" or \
                    entries[0]["condition"] != dict(family="damping", parameter="bthigh_damping",
                                                   severity=severity, schedule="fixed"):
                raise ValueError("Held-out bank protocol differs")
            held.append((seed, label, entries[0]["sha256"], args.heldout_root/filename))
    validate_bank_partition(train_hashes, [(s,l,h) for s,l,h,_ in dev], [(s,l,h) for s,l,h,_ in held])
    for _, _, sha, path in dev + held:
        if file_sha256(path) != sha:
            raise ValueError(f"Bank SHA-256 mismatch: {path}")
    if reference is not None:
        for group, entries in (("development", dev), ("evaluation", held)):
            observed = [(s,l,h) for s,l,h,_ in entries]
            expected = [(e["seed"],e["label"],e["sha256"]) for e in reference_manifest[group]]
            if observed != expected:
                raise ValueError(f"Sweep {group} partition differs from P1")
    # All input identity checks happen before creating an output directory.
    args.output.mkdir(parents=True)
    np.save(args.output / "minibatch_tape.npy", tape, allow_pickle=False)
    source = dict(status="RUNNING", nominal=str(args.nominal), checkpoint_sha256=loaded.descriptor.source_sha256,
                  fixed_run=str(args.fixed_run), train_file_sha256=train_hashes,
                  tape_sha256=tape_hash, tape_file_sha256=file_sha256(args.output/"minibatch_tape.npy"),
                  development=[dict(seed=s,label=l,path=str(f),sha256=h) for s,l,h,f in dev],
                  evaluation=[dict(seed=s,label=l,path=str(f),sha256=h) for s,l,h,f in held],
                  radii=list(radii), radius_selection="minimum shifted development H1 at update 50; smaller radius breaks ties",
                  milestones=list(MILESTONES), expensive_geometry_milestones=[0,10,50],
                  update_count=50, batch_size=64, tape_seed=42000001)
    if reference is not None:
        source.update(reference_p1=str(args.reference_p1),
                      reference_manifest_sha256=file_sha256(args.reference_p1/"manifest.json"),
                      stop_degradation=args.stop_degradation,
                      candidate_radii=list(radii),
                      baseline_source="stored original P1 Adam; not rerun")
    (args.output / "manifest.json").write_text(json.dumps(source, indent=2)+"\n")
    controller = CheckpointComposer(loaded).compose("frozen")
    model = controller.model.to(args.device)
    layout = prepare_predictor(model)
    fixed_hash = {k:v for k,v in model_hashes(model).items() if k not in ("model","dynamics")}
    initial = deepcopy(model._dynamics.state_dict())
    initial_flat = layout.flatten(tuple(p.detach().clone() for p in layout.parameters(model)))
    if reference is not None:
        reference_start = load_predictor_snapshot(args.reference_p1,"adam",0)
        if not torch.equal(initial_flat.detach().cpu().double(), predictor_vector(reference_start)):
            raise ValueError("Sweep initial predictor differs from the verified P1 Adam predictor")
    # Frozen encodings make the step loss identical to DynamicsAdaptation.loss.
    def encode_group(entries):
        result = []
        for seed,label,sha,path in entries:
            with np.load(path, allow_pickle=False) as bank:
                o = np.asarray(bank["observations"],dtype=np.float32)
                a = np.asarray(bank["actions"],dtype=np.float32)
            if len(o) != len(a)+1 or not np.isfinite(o).all() or not np.isfinite(a).all():
                raise ValueError(f"Malformed bank: {path}")
            result.append((seed,label,encoded_batch(model,o[:-1],a,o[1:]),o,a))
        return result
    dev_banks = encode_group(dev)
    def h3(o,a):
        from evaluate_objective_matrix_prediction import prediction_mse
        return prediction_mse(model,o,a,args.device,max_horizon=3)[3]
    def mean_h1(group,label):
        with torch.no_grad():
            return float(np.mean([float(predictor_loss(model,batch)) for _,name,batch,_,_ in group if name==label]))
    geometry_batch = dev_banks[1][2]  # shifted physical calibration, seed 41000002
    trajectories, milestones, dev_final = [], [], {}
    completed_arms = []
    planned_arms = (("adam",0.),) + tuple((f"sam_{r:g}",r) for r in radii) if reference is None else \
                   tuple((f"sam_{r:g}",r) for r in radii)
    adam_reference = None
    if reference is not None:
        adam_reference = next(x for x in reference_milestones if x["arm"]=="adam" and int(x["step"])==50)
        adam_updates = {int(x["step"]):x for x in reference_updates if x["arm"]=="adam"}
    for arm, radius in planned_arms:
        model._dynamics.load_state_dict(initial)
        optimizer = fresh_adam(model,lr=1e-4)
        if optimizer.state:
            raise AssertionError("Optimizer was not fresh")
        if reference is not None:
            expected_group = {k:v for k,v in reference_start["optimizer"]["param_groups"][0].items()
                              if k != "params"}
            observed_group = {k:v for k,v in optimizer.state_dict()["param_groups"][0].items()
                              if k != "params"}
            if observed_group != expected_group:
                raise ValueError("Sweep Adam hyperparameters differ from original P1")
        if not torch.equal(layout.flatten(tuple(p.detach() for p in layout.parameters(model))), initial_flat):
            raise AssertionError("Arms did not share the identical initial predictor")
        if {id(p) for group in optimizer.param_groups for p in group["params"]} != \
                {id(p) for p in layout.parameters(model)}:
            raise AssertionError("Optimizer parameter set differs")
        last_delta = torch.zeros_like(initial_flat)
        last_before = None
        def record(step):
            row = dict(arm=arm,radius=radius,step=step,
                       development_nominal_h1=mean_h1(dev_banks,"nominal"),
                       development_shifted_h1=mean_h1(dev_banks,"shifted"))
            if reference is not None:
                current = layout.flatten(tuple(p.detach() for p in layout.parameters(model))).detach().cpu().double()
                baseline = predictor_vector(load_predictor_snapshot(args.reference_p1,"adam",step))
                row["adam_parameter_gap"] = float((current-baseline).norm())
                initial_cpu = initial_flat.detach().cpu().double()
                a, b = current-initial_cpu, baseline-initial_cpu
                row["adam_cumulative_update_cosine"] = vector_cosine(a,b) if step else None
            if step in (0,10,50):
                loss_fn=lambda: predictor_loss(model,geometry_batch)
                value, g=gradient(model,loss_fn,layout); g=g.detach()
                op=lambda v:hvp(model,loss_fn,v,layout)
                pairs=lanczos_extremes(op,layout.size,k=1,iterations=args.lanczos_iterations,
                                       seed=42000001,dtype=g.dtype,device=g.device,tolerance=1e-3)
                d=last_delta
                h=op(d) if step else torch.zeros_like(d)
                row.update(geometry_loss=float(value.detach()),gradient_norm=float(g.norm()),
                           directional_curvature=float(torch.dot(d,h)/d.square().sum()) if step and d.norm() else None,
                           eigenspace_alignment=float(sum(torch.dot(d,x["vector"])**2 for x in pairs)/d.square().sum())
                               if step and d.norm() else None,
                           eigenvalues=[x["value"] for x in pairs],
                           eigenpair_relative_residuals=[x["relative_residual"] for x in pairs],
                           eigenpair_converged=[x["converged"] for x in pairs])
                if step and last_before is not None:
                    current=deepcopy(model._dynamics.state_dict())
                    model._dynamics.load_state_dict(last_before)
                    before_value,before_g=gradient(model,loss_fn,layout)
                    before_h=hvp(model,loss_fn,d,layout)
                    model._dynamics.load_state_dict(current)
                    row.update(taylor_change=float(torch.dot(before_g.detach(),d)+.5*torch.dot(d,before_h)),
                               measured_change=float(value.detach()-before_value.detach()))
            milestones.append(row)
            torch.save(dict(step=step,arm=arm,radius=radius,predictor=deepcopy(model._dynamics.state_dict()),
                            optimizer=deepcopy(optimizer.state_dict()),tape_sha256=tape_hash),
                       args.output/f"snapshot-{arm}-{step:02d}.pt")
        record(0)
        unstable = None
        for index,indices in enumerate(tape,1):
            batch=encoded_batch(model,obs[indices],actions[indices],next_obs[indices])
            last_before=deepcopy(model._dynamics.state_dict()) if index in (10,50) else None
            if args.device=="cuda": torch.cuda.synchronize()
            try:
                trace=predictor_step(layout.parameters(model),optimizer,lambda batch=batch:predictor_loss(model,batch),
                                     strategy="adam" if radius==0 else "sam_adam",sam_radius=radius,
                                     consistency_coef=1.,clip_norm=10.,capture_displacement=True)
            except (ValueError, RuntimeError) as error:
                if reference is None or not any(word in str(error).lower() for word in
                                                   ("nonfinite", "non-finite", "finite gradient")):
                    raise
                unstable = dict(radius=radius, step=index, error=str(error))
                break
            if args.device=="cuda": torch.cuda.synchronize()
            if not all(math.isfinite(x) for x in (trace.loss, trace.raw_gradient_norm,
                       trace.clipped_gradient_norm, trace.displacement_norm,
                       trace.sam_gradient_norm if trace.sam_gradient_norm is not None else 0.)) or \
                    not torch.isfinite(trace.displacement).all():
                if reference is None:
                    raise FloatingPointError("Nonfinite P1 update")
                unstable = dict(radius=radius,step=index,error="nonfinite update trace")
                break
            last_delta=trace.displacement
            current=layout.flatten(tuple(p.detach() for p in layout.parameters(model)))
            if trace.optimizer_steps!=index:
                raise AssertionError("Adam state did not advance exactly once")
            trajectories.append(dict(arm=arm,radius=radius,step=index,training_batch_loss=trace.loss,
                raw_gradient_norm=trace.raw_gradient_norm,
                clipped_gradient_norm=trace.clipped_gradient_norm,sam_second_gradient_norm=trace.sam_gradient_norm,
                epsilon_norm=trace.epsilon_norm,displacement_norm=trace.displacement_norm,
                update_norm=trace.displacement_norm,update_cosine=trace.update_cosine,
                cumulative_displacement=float((current-initial_flat).norm()),
                optimizer_steps=trace.optimizer_steps,wall_seconds=trace.wall_time,
                adam_update_norm_difference=(trace.displacement_norm-float(adam_updates[index]["update_norm"]))
                    if reference is not None else None,
                numerically_stable=True))
            if index in MILESTONES: record(index)
        if unstable is not None:
            source.update(stop_reason="numerical_instability",instability=unstable)
            trajectories = [row for row in trajectories if row["arm"] != arm]
            milestones = [row for row in milestones if row["arm"] != arm]
            if not completed_arms:
                source["status"] = "NUMERICALLY_UNSTABLE"
                (args.output/"manifest.json").write_text(json.dumps(source,indent=2)+"\n")
                return
            break
        if {k:v for k,v in model_hashes(model).items() if k not in ("model","dynamics")}!=fixed_hash:
            raise AssertionError("Frozen model component changed")
        dev_final[radius]=milestones[-1]["development_shifted_h1"] if radius else None
        completed_arms.append(arm)
        if reference is not None:
            last = milestones[-1]
            reason = development_stop_reason(last["development_shifted_h1"],last["development_nominal_h1"],
                float(adam_reference["development_shifted_h1"]),float(adam_reference["development_nominal_h1"]),
                threshold=args.stop_degradation)
            if reason:
                source["stop_reason"] = reason
                break
    if reference is not None:
        old_sam = {float(x["radius"]):float(x["development_shifted_h1"])
                   for x in reference_milestones if x["arm"]!="adam" and int(x["step"])==50}
        selection_losses = old_sam | dev_final
    else:
        selection_losses = {r:dev_final[r] for r in RADII}
    selected=select_radius(selection_losses, tuple(sorted(selection_losses)))
    # Selection is frozen before any final held-out prediction is evaluated.
    source["selected_radius"] = selected
    (args.output / "manifest.json").write_text(json.dumps(source,indent=2)+"\n")
    eval_banks=encode_group(held)
    for row in milestones:
        snapshot=torch.load(args.output/f"snapshot-{row['arm']}-{row['step']:02d}.pt",
                            map_location=args.device,weights_only=False)
        model._dynamics.load_state_dict(snapshot["predictor"])
        row.update(nominal_h1=mean_h1(eval_banks,"nominal"),shifted_h1=mean_h1(eval_banks,"shifted"),
                   nominal_h3=float(np.mean([h3(o,a) for _,label,_,o,a in eval_banks if label=="nominal"])),
                   shifted_h3=float(np.mean([h3(o,a) for _,label,_,o,a in eval_banks if label=="shifted"])))
    rows_csv(args.output/"updates.csv",trajectories)
    rows_csv(args.output/"milestones.csv",milestones)
    if reference is not None:
        rows_csv(args.output/"comparison_milestones.csv",
                 [dict(x, source="reference_p1") for x in reference_milestones if x["arm"]=="adam"] +
                 [dict(x, source="new_sweep") for x in milestones])
    source.update(wall_seconds=time.perf_counter()-started,
                  gpu_peak_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else None)
    if reference is not None:
        source["completed_arms"] = completed_arms
    (args.output/"manifest.json").write_text(json.dumps(source,indent=2)+"\n")
    if reference is None:
        render_existing(args.output)
    else:
        render_figures(args.output,trajectories + [x for x in reference_updates if x["arm"]=="adam"],
                       milestones + [x for x in reference_milestones if x["arm"]=="adam"],
                       arms=("adam",)+tuple(completed_arms))
        render_sweep_gap(args.output,milestones,completed_arms)
        source["figure_sha256"] = {name:file_sha256(args.output/name) for name in
                                   ("updates.png","training_loss.png","losses.png","curvature.png",
                                    "adam_parameter_gap.png")}
        source["status"]="PASS"
        (args.output/"manifest.json").write_text(json.dumps(source,indent=2)+"\n")


if __name__=="__main__": main()

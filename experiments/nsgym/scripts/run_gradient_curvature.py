#!/usr/bin/env python3
"""Offline G1–G3 predictor geometry on verified HalfCheetah banks."""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import platform
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))


def write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nominal", type=Path, required=True)
    p.add_argument("--paired", type=Path, required=True)
    p.add_argument("--paired-sha256", required=True)
    p.add_argument("--paired-manifest", type=Path, required=True)
    p.add_argument("--observational-nominal", type=Path)
    p.add_argument("--observational-nominal-sha256")
    p.add_argument("--observational-shifted", type=Path)
    p.add_argument("--observational-shifted-sha256")
    p.add_argument("--observational-samples", type=int, default=32)
    p.add_argument("--train-count", type=int, default=16)
    p.add_argument("--lanczos-iterations", type=int, default=16)
    p.add_argument("--eigenpairs-per-end", type=int, default=2)
    p.add_argument("--residual-tolerance", type=float, default=1e-3)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--clip-norm", type=float, default=10.)
    p.add_argument("--consistency-coef", type=float, default=1.)
    p.add_argument("--sam-radius", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists() or args.train_count < 1 or args.observational_samples < 1 or args.sam_radius <= 0 or args.lr <= 0:
        p.error("New output directory and positive sample counts required")
    import numpy as np
    import torch
    from research.dynamics_shift.checkpoints import file_sha256, load_checkpoint, model_hashes
    from research.dynamics_shift.composer import CheckpointComposer
    from research.dynamics_shift.flatness import PredictorGeometry
    from research.dynamics_shift.gradient_curvature import ParameterLayout, gradient, hvp, lanczos_extremes
    from research.dynamics_shift.paired_bank import load_paired_bank
    from research.dynamics_shift.update_geometry import (encoded_batch, fresh_adam, one_step,
                                                          predictor_loss, prepare_predictor)
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    paired = load_paired_bank(args.paired, args.paired_sha256, manifest=args.paired_manifest)
    if args.train_count >= len(paired.actions):
        p.error("Training rows must leave at least one held-out paired row")
    loaded = load_checkpoint(args.nominal, expected_task="nsgym-halfcheetah", expected_action_dim=6)
    source_manifest = json.loads((Path(paired.metadata["source_bank"]).parent / "manifest.json").read_text())
    if source_manifest["expected_checkpoint_sha256"] != loaded.descriptor.source_sha256:
        raise ValueError("Paired source bank used another nominal checkpoint")
    controller = CheckpointComposer(loaded).compose("frozen")
    model = controller.model.to(args.device)
    fixed_hashes = model_hashes(model)
    layout = prepare_predictor(model)
    geometry = PredictorGeometry.from_model(model)
    train_slice = slice(0, args.train_count)
    hold_slice = slice(args.train_count, None)
    training = encoded_batch(model, paired.observations[train_slice], paired.actions[train_slice],
                             paired.shifted_next[train_slice])
    banks = {
        "paired_nominal": encoded_batch(model, paired.observations[hold_slice], paired.actions[hold_slice],
                                        paired.nominal_next[hold_slice]),
        "paired_shifted": encoded_batch(model, paired.observations[hold_slice], paired.actions[hold_slice],
                                        paired.shifted_next[hold_slice]),
    }
    observational = (args.observational_nominal, args.observational_nominal_sha256,
                     args.observational_shifted, args.observational_shifted_sha256)
    if any(x is not None for x in observational):
        if not all(observational):
            p.error("Both observational banks and SHA-256 values are required")
        from research.dynamics_shift.flatness_evaluation import _bank_arrays
        for label, path, sha in (("observational_nominal", args.observational_nominal,
                                  args.observational_nominal_sha256),
                                 ("observational_shifted", args.observational_shifted,
                                  args.observational_shifted_sha256)):
            obs, actions = _bank_arrays(path, sha)
            count = min(args.observational_samples, len(actions))
            banks[label] = encoded_batch(model, obs[:count], actions[:count], obs[1:count+1])
    rows, spectra = [], {}
    for label, batch in banks.items():
        loss_fn = lambda batch=batch: predictor_loss(model, batch)
        value, grad = gradient(model, loss_fn, layout)
        grad = grad.detach()
        operator = lambda vector, loss_fn=loss_fn: hvp(model, loss_fn, vector, layout)
        eigens = lanczos_extremes(operator, layout.size, k=args.eigenpairs_per_end,
                                  iterations=args.lanczos_iterations, seed=args.seed,
                                  dtype=grad.dtype, device=grad.device,
                                  tolerance=args.residual_tolerance)
        spectra[label] = eigens
        rows.append(dict(study="G1", bank=label, kind="gradient", index="", loss=float(value.detach()),
                         gradient_norm=float(grad.norm()), eigenvalue="", residual="", converged="",
                         projection="", directional_curvature=float(torch.dot(grad,operator(grad))/grad.square().sum()),
                         scaled_gradient_norm=float(layout.scale_vector(grad,geometry.scales).norm())))
        for i, pair in enumerate(eigens):
            rows.append(dict(study="G1", bank=label, kind="eigenpair", index=i, loss="",
                             gradient_norm="", eigenvalue=pair["value"],
                             residual=pair["relative_residual"], converged=pair["converged"],
                             projection=float(torch.dot(grad, pair["vector"])),
                             directional_curvature=float(torch.dot(pair["vector"], operator(pair["vector"])))))
        spectra[label] = dict(gradient=grad, eigenpairs=eigens, loss=float(value.detach()))
    alignment = []
    for a, b, estimand in (("paired_nominal", "paired_shifted", "transition_law"),
                           ("observational_nominal", "observational_shifted", "law_plus_visitation")):
        if a in spectra and b in spectra:
            x, y = spectra[a]["gradient"], spectra[b]["gradient"]
            alignment.append(dict(estimand=estimand, nominal=a, shifted=b,
                gradient_difference_norm=float((y-x).norm()),
                gradient_cosine=float(torch.dot(x,y)/(x.norm()*y.norm()))))
    base_predictor = deepcopy(model._dynamics.state_dict())
    traces = []
    initial_optimizer_states = []
    for method in ("adam", "sam"):
        model._dynamics.load_state_dict(base_predictor)
        optimizer = fresh_adam(model, lr=args.lr)
        trace = one_step(model, training, optimizer, method=method, clip_norm=args.clip_norm,
                         consistency_coef=args.consistency_coef,
                         sam_radius=args.sam_radius if method == "sam" else None)
        traces.append(trace)
        initial_optimizer_states.append(trace.optimizer_before)
        if {k:v for k,v in model_hashes(model).items() if k not in ("model","dynamics")} != \
                {k:v for k,v in fixed_hashes.items() if k not in ("model","dynamics")}:
            raise AssertionError("Frozen component changed")
        for label in ("paired_nominal", "paired_shifted"):
            batch = banks[label]
            measured = float(predictor_loss(model, batch).detach()) - spectra[label]["loss"]
            model._dynamics.load_state_dict(base_predictor)
            operator = lambda v, batch=batch: hvp(model, lambda: predictor_loss(model,batch), v, layout)
            delta = trace.displacement
            first = torch.dot(spectra[label]["gradient"], delta)
            second = .5 * torch.dot(delta, operator(delta))
            projection = sum(float(torch.dot(delta, x["vector"])**2) for x in spectra[label]["eigenpairs"])
            rows.append(dict(study="G2" if method == "adam" else "G3", bank=label,
                             kind="update", index=method, loss=measured,
                             gradient_norm=float(trace.gradient.norm()), eigenvalue="", residual="",
                             converged="", projection=projection,
                             directional_curvature=float(torch.dot(delta, operator(delta)) / delta.square().sum()),
                             scaled_update_norm=float(layout.scale_vector(delta,geometry.scales,inverse=True).norm())))
            for index, pair in enumerate(spectra[label]["eigenpairs"]):
                rows.append(dict(study="G2" if method == "adam" else "G3",bank=label,
                                 kind="update_eigenprojection",index=index,loss="",gradient_norm="",
                                 eigenvalue=pair["value"],residual=pair["relative_residual"],
                                 converged=pair["converged"],projection=float(torch.dot(delta,pair["vector"])),
                                 directional_curvature=""))
            alignment.append(dict(estimand=f"{method}_{label}", nominal="", shifted="",
                                  gradient_difference_norm=float(delta.norm()),
                                  gradient_cosine=float(torch.dot(trace.gradient,delta) /
                                                        (trace.gradient.norm()*delta.norm())),
                                  taylor_first=float(first), taylor_second=float(second),
                                  taylor_total=float(first+second), measured_change=measured,
                                  taylor_error=measured-float(first+second)))
            model._dynamics.load_state_dict({k:v+d.reshape(v.shape) for (k,v),d in zip(
                base_predictor.items(), layout.unflatten(delta))})
    model._dynamics.load_state_dict(base_predictor)
    sam = traces[1]
    approximation = traces[0].gradient + hvp(model,lambda: args.consistency_coef * predictor_loss(model,training),
                                              sam.epsilon,layout)
    alignment.append(dict(estimand="sam_gradient_first_order",nominal="",shifted="",
                          gradient_difference_norm=float((sam.sam_gradient-approximation).norm()),
                          gradient_cosine=float(torch.dot(sam.sam_gradient,approximation)/
                                                (sam.sam_gradient.norm()*approximation.norm()))))
    if initial_optimizer_states[0] != initial_optimizer_states[1]:
        raise AssertionError("Adam and SAM optimizer initial states differ")
    if model_hashes(model) != fixed_hashes:
        raise AssertionError("Nominal model not restored")
    if file_sha256(loaded.descriptor.path) != loaded.descriptor.source_sha256:
        raise AssertionError("Checkpoint changed")
    if file_sha256(args.paired) != args.paired_sha256:
        raise AssertionError("Paired bank changed")
    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output / "geometry.csv", rows)
    write_rows(args.output / "comparisons.csv", alignment)
    torch.save({label:dict(gradient=item["gradient"].cpu(),
                          eigenpairs=[dict(value=e["value"],vector=e["vector"].cpu(),
                                           relative_residual=e["relative_residual"],converged=e["converged"])
                                      for e in item["eigenpairs"]]) for label,item in spectra.items()},
               args.output / "curvature.pt")
    torch.save({trace.method: dict(gradient=trace.gradient.cpu(),
                clipped_gradient=trace.clipped_gradient.cpu(),
                sam_gradient=trace.sam_gradient.cpu() if trace.sam_gradient is not None else None,
                epsilon=trace.epsilon.cpu(), displacement=trace.displacement.cpu(),
                optimizer_before=trace.optimizer_before, optimizer_after=trace.optimizer_after)
                for trace in traces}, args.output / "updates.pt")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7,4))
    for label, item in spectra.items():
        ax.plot([e["value"] for e in item["eigenpairs"]], marker="o", label=label)
    ax.axhline(0, color="black", linewidth=.6)
    ax.set(xlabel="Extreme Ritz pair", ylabel="Hessian eigenvalue")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output / "curvature_spectrum.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    for trace in traces:
        pairs = [x for x in alignment if x["estimand"].startswith(trace.method+"_paired")]
        ax.scatter([x["taylor_total"] for x in pairs], [x["measured_change"] for x in pairs], label=trace.method)
    ax.set(xlabel="Second-order Taylor change", ylabel="Measured held-out change")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "taylor_vs_measured.png", dpi=160)
    plt.close(fig)
    sources = [Path(__file__), ROOT / "tdmpc2/research/dynamics_shift/gradient_curvature.py",
               ROOT / "tdmpc2/research/dynamics_shift/update_geometry.py",
               ROOT / "tdmpc2/research/dynamics_shift/paired_bank.py",
               ROOT / "tdmpc2/research/dynamics_shift/flatness.py",
               ROOT / "tdmpc2/research/dynamics_shift/flatness_evaluation.py"]
    converged = all(pair["converged"] for item in spectra.values() for pair in item["eigenpairs"])
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() != "Darwin":
        peak_rss *= 1024
    provenance = dict(status="PASS" if converged else "INCOMPLETE_EIGEN_RESIDUALS",
        task="nsgym-halfcheetah", parameter="bthigh_damping",
        severity=2., checkpoint_sha256=loaded.descriptor.source_sha256,
        paired_bank_sha256=args.paired_sha256,
        observational_bank_sha256=[args.observational_nominal_sha256,args.observational_shifted_sha256],
        source_sha256={str(path.resolve()):file_sha256(path) for path in sources},
        model_component_hashes=fixed_hashes, optimizer_state="fresh_predictor_only",
        coordinate="raw_euclidean", secondary_geometry_scales=geometry.scales,
        training_rows=args.train_count, heldout_rows=len(paired.actions)-args.train_count,
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        wall_seconds=time.perf_counter()-started,
        peak_rss_bytes=peak_rss,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if args.device=="cuda" else None,
        files={name:file_sha256(args.output/name) for name in ("geometry.csv","comparisons.csv","curvature.pt","updates.pt",
                                                            "curvature_spectrum.png","taylor_vs_measured.png")})
    (args.output / "manifest.json").write_text(json.dumps(provenance,indent=2,sort_keys=True)+"\n")
    print(args.output)


if __name__ == "__main__":
    main()

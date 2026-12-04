#!/usr/bin/env python3
"""Read-only final control evaluation on a fixed prefix of held-out seeds."""

import argparse
from pathlib import Path
import time

import run_dynamics_only_ttt as t


def load_verified_snapshot(args, torch):
    """Load a final online snapshot with the historical protocol checks."""
    original_sha = t.digest(args.snapshot)
    payload = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    identity, config = payload["identity"], payload["configuration"]
    if (config["evaluation_seeds"] != list(range(43000001, 43000021)) or
            t.digest(args.checkpoint / "model.pt") != t.SHA or payload["checkpoint_sha256"] != t.SHA):
        raise ValueError("Official held-out split or nominal checkpoint differs")
    if (identity["parameter"] not in ("bthigh_damping", "torso_mass") or
            identity["adaptation_seed"] not in (42000001, 42000002, 42000003) or
            float(identity["severity"]) not in (0.5, 0.75, 1., 1.25, 1.5, 2.)):
        raise ValueError("Unexpected adaptation condition or seed")
    strategy = config.get("predictor_update_strategy", "adam")
    if strategy != ("sam_adam" if args.method.endswith("SAM") else "adam"):
        raise ValueError("Method and optimizer strategy differ")
    if args.method.startswith("DQ"):
        import run_dynamics_q as dq
        if (identity["method"] != "dynamics_q_118" or identity["schedule"] != "fixed" or
                payload["adapter"]["transitions"] != 3000):
            raise ValueError("Expected final fixed Dynamics+Q snapshot")
        item = dict(**identity, snapshot=str(args.snapshot.resolve()), snapshot_sha256=original_sha)
        agent, adapter = dq.load_final(args, config, item)
        hold = adapter.held_out()
    else:
        if (identity["method"] != "decision" or identity["schedule"] != "fixed" or
                identity["synthetic"] or payload["adapter"]["counters"][1] != 3000):
            raise ValueError("Expected final fixed dynamics-only snapshot")
        if "replay_provenance" in payload:
            if payload["source_hashes"] != t.source_hashes(argparse.Namespace(config=t.DEFAULT)):
                raise ValueError("Dynamics-only source hashes differ")
            if payload["replay_provenance"]["sha256"] != t.tree_hash(payload["adapter"]["replay"]):
                raise ValueError("Dynamics-only replay hash differs")
        agent, _ = t.load_agent(argparse.Namespace(checkpoint=args.checkpoint, synthetic=False))
        adapter = t.make_adapter(agent, config, "decision", identity["adaptation_seed"])
        if t.tree_hash(adapter.fixed_state()) != payload["fixed_hash"]:
            raise ValueError("Frozen model component differs")
        adapter.load_state_dict(payload["adapter"])
        if t.tree_hash(agent.model.state_dict()) != payload["model_hash"]:
            raise ValueError("Loaded dynamics-only model differs")
        hold = adapter.held_out(allow_in_episode=True)
    return payload, identity, config, agent, adapter, hold, original_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--method", choices=("D-Adam", "D-SAM", "DQ-Adam", "DQ-SAM"), required=True)
    parser.add_argument("--mode", choices=("shifted", "nominal"), required=True)
    parser.add_argument("--evaluation-seed-count", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.evaluation_seed_count <= 20:
        parser.error("Evaluation seed count must be 1..20")
    t.dependencies()
    import torch

    started = time.perf_counter()
    payload, identity, config, agent, adapter, hold, original_sha = load_verified_snapshot(args, torch)
    model_before = t.tree_hash(agent.model.state_dict())
    adapter_before = t.tree_hash(adapter.state_dict())
    auxiliary_before = t.tree_hash(t.aux_state(agent))
    condition = {key: identity[key] for key in ("parameter", "severity")}
    rows = []
    with hold:
        for seed in config["evaluation_seeds"][:args.evaluation_seed_count]:
            t.seeded(seed)
            schedule = "fixed" if args.mode == "shifted" else "nominal"
            env = t.environment(config, condition, schedule)
            try:
                steps = [item[0] for item in t.rollout(agent, adapter, config, condition,
                                                        schedule, seed, env, 0, False)]
                if len(steps) != 1000 or not steps[-1]["truncated"] or steps[-1]["terminated"]:
                    raise ValueError("Episode horizon or termination differs")
                actual = env.nominal_value * (float(identity["severity"]) if args.mode == "shifted" else 1.)
                if any(abs(step["actual_parameter"] - actual) > 1e-10 for step in steps):
                    raise ValueError("Physical shift readback differs")
                rows.append(dict(parameter=identity["parameter"], severity=identity["severity"],
                    adaptation_seed=identity["adaptation_seed"], method=args.method, mode=args.mode,
                    evaluation_seed=seed, episode_return=sum(step["reward"] for step in steps),
                    episode_length=len(steps), actual_parameter=actual))
            finally:
                env.close()
            print(f"EVAL {args.method} {args.mode} {identity['parameter']} k={identity['severity']} "
                  f"adaptation={identity['adaptation_seed']} {len(rows)}/{args.evaluation_seed_count}", flush=True)
    if (t.tree_hash(agent.model.state_dict()) != model_before or
            t.tree_hash(adapter.state_dict()) != adapter_before or
            t.tree_hash(t.aux_state(agent)) != auxiliary_before or
            t.digest(args.snapshot) != original_sha):
        raise ValueError("Evaluation changed model, optimizer, replay or checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    t.rows(args.output / "heldout_results.csv", rows)
    t.js(args.output / "manifest.json", dict(identity=identity, method=args.method, mode=args.mode,
        evaluation_seeds=config["evaluation_seeds"][:args.evaluation_seed_count],
        checkpoint_sha256=t.SHA, snapshot_sha256=original_sha,
        result_sha256=t.digest(args.output / "heldout_results.csv"),
        read_only=True, full_20_seed_protocol=args.evaluation_seed_count == 20))
    t.js(args.output / "completion.json", dict(status="PASS", rows=len(rows),
        optimizer_steps=0, replay_writes=0, model_and_adapter_unchanged=True,
        physical_readback="PASS", wall_seconds=time.perf_counter() - started))
    print("PASS", args.output, flush=True)


if __name__ == "__main__":
    main()

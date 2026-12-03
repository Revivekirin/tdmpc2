#!/usr/bin/env python3
"""Read-only nominal control evaluation of one historical D-Adam final snapshot."""

import argparse
from pathlib import Path

import run_dynamics_only_ttt as t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    t.dependencies()
    import torch

    payload = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    identity, config = payload["identity"], payload["configuration"]
    if (identity["method"] != "decision" or identity["schedule"] != "fixed" or identity["synthetic"] or
            config.get("predictor_update_strategy", "adam") != "adam" or
            payload["adapter"]["counters"][1] != 3000 or
            config["evaluation_seeds"] != list(range(43000001, 43000021))):
        raise ValueError("Expected real fixed D-Adam 3000-transition snapshot and 20 held-out seeds")
    if (t.digest(args.checkpoint / "model.pt") != t.SHA or
            payload["checkpoint_sha256"] != t.SHA):
        raise ValueError("Nominal checkpoint hash mismatch")
    agent, _ = t.load_agent(argparse.Namespace(checkpoint=args.checkpoint, synthetic=False))
    adapter = t.make_adapter(agent, config, "decision", identity["adaptation_seed"])
    if t.tree_hash(adapter.fixed_state()) != payload["fixed_hash"]:
        raise ValueError("Fixed model mismatch")
    adapter.load_state_dict(payload["adapter"])
    if t.tree_hash(agent.model.state_dict()) != payload["model_hash"]:
        raise ValueError("Snapshot model mismatch")
    before, aux = t.tree_hash(adapter.state_dict()), t.tree_hash(t.aux_state(agent))
    if aux != payload["auxiliary_hash"]:
        raise ValueError("Original auxiliary state mismatch")
    condition = {key: identity[key] for key in ("parameter", "severity")}
    rows = []
    with adapter.held_out(allow_in_episode=True):
        for seed in config["evaluation_seeds"]:
            t.seeded(seed)
            env = t.environment(config, condition, "nominal")
            try:
                steps = [item[0] for item in t.rollout(agent, adapter, config, condition,
                                                        "nominal", seed, env, 0, False)]
                if len(steps) != 1000 or not steps[-1]["truncated"] or steps[-1]["terminated"]:
                    raise ValueError("Nominal episode length or termination differs")
                if any(abs(step["actual_parameter"] - step["nominal_parameter"]) > 1e-10 for step in steps):
                    raise ValueError("Nominal physical readback differs")
                rows.append(dict(kind="nominal", seed=seed,
                                 episode_return=sum(step["reward"] for step in steps),
                                 episode_length=len(steps)))
            finally:
                env.close()
            print(f"NOMINAL {identity['parameter']} k={identity['severity']} adaptation={identity['adaptation_seed']} "
                  f"evaluation={seed} ({len(rows)}/20)", flush=True)
    if t.tree_hash(adapter.state_dict()) != before or t.tree_hash(t.aux_state(agent)) != aux:
        raise ValueError("Evaluation changed model, optimizer or replay")
    args.output.mkdir(parents=True, exist_ok=False)
    t.rows(args.output / "heldout_episodes.csv", rows)
    t.js(args.output / "manifest.json", dict(identity=identity, mode="nominal", budget=3000,
        evaluation_seeds=config["evaluation_seeds"], checkpoint_sha256=t.SHA,
        snapshot_sha256=t.digest(args.snapshot), optimizer_steps=0, replay_writes=0))
    t.js(args.output / "completion.json", dict(status="PASS", rows=20,
        model_and_adapter_unchanged=True, physical_readback="PASS"))


if __name__ == "__main__":
    main()

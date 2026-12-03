#!/usr/bin/env python3
"""Collect bounded, independent HalfCheetah damping counterfactuals."""
import argparse
import json
from pathlib import Path
import platform
import resource
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tdmpc2"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-bank", type=Path, required=True,
                   help="Existing nominal bank NPZ containing integration_states and actions")
    p.add_argument("--source-sha256", required=True)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    args = p.parse_args(argv)
    started = time.perf_counter()
    if args.count < 1 or args.output.exists():
        p.error("Positive count and nonexistent output required")
    from research.dynamics_shift.checkpoints import file_sha256
    from research.dynamics_shift.paired_bank import validate_arrays
    if file_sha256(args.source_bank) != args.source_sha256:
        raise ValueError("Source bank hash mismatch")
    index_path = args.source_bank.parent / "dataset_index.json"
    index_sha = None
    source_manifest_path = args.source_bank.parent / "manifest.json"
    source_manifest_sha = None
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        matches = [item for item in index if item["file"] == args.source_bank.name]
        if len(matches) != 1 or matches[0]["sha256"] != args.source_sha256 or \
                matches[0]["source"] != "nominal_primary_policy":
            raise ValueError("Source bank index/protocol mismatch")
        index_sha = file_sha256(index_path)
    if source_manifest_path.is_file():
        source_manifest = json.loads(source_manifest_path.read_text())
        if source_manifest.get("stage") != "bank" or source_manifest.get("policy") != "primary":
            raise ValueError("Source bank manifest protocol mismatch")
        source_manifest_sha = file_sha256(source_manifest_path)
    from validate_physics import restore, state, model_arrays
    from envs.nsgym.severity import SeverityHalfCheetah
    with np.load(args.source_bank, allow_pickle=False) as source:
        states = source["integration_states"].copy()
        actions = source["actions"].copy()
        source_observations = source["observations"].copy()
        if len(states) != len(actions) or args.count > len(actions) or actions.shape[1:] != (6,):
            raise ValueError("Source state/action alignment differs")
    indices = np.sort(np.random.default_rng(args.seed).choice(len(actions), args.count, replace=False))
    arrays = {key: [] for key in ("observations", "shifted_observations", "actions",
        "nominal_next", "shifted_next", "source_states", "nominal_readback", "shifted_readback")}
    nominal = SeverityHalfCheetah(parameter="bthigh_damping", severity=1., schedule="fixed", max_episode_steps=1)
    shifted = SeverityHalfCheetah(parameter="bthigh_damping", severity=2., schedule="fixed", max_episode_steps=1)
    try:
        base = nominal.nominal_value
        if abs(base-shifted.nominal_value) > 1e-12:
            raise ValueError("Environment nominal parameter differs")
        for index in indices:
            pre, successors, readbacks = [], [], []
            for env in (nominal, shifted):
                env.reset(seed=args.seed)
                restore(env, states[index], 1e-10)
                np.testing.assert_allclose(state(env), states[index], rtol=0, atol=1e-10)
                pre.append(env.unwrapped._get_obs().copy())
                successor, _, terminated, _, _ = env.step(actions[index])
                if terminated:
                    raise ValueError("Unexpected terminal transition")
                successors.append(successor.copy())
                readbacks.append(env.readback())
            np.testing.assert_allclose(pre[0], pre[1], rtol=0, atol=1e-10)
            np.testing.assert_allclose(pre[0], source_observations[index], rtol=0, atol=1e-10)
            # The official setter should alter this one model array and scalar.
            nm, sm = nominal.unwrapped.model, shifted.unwrapped.model
            normal_arrays, shifted_arrays = model_arrays(nominal), model_arrays(shifted)
            for name in normal_arrays:
                if name != "dof_damping":
                    np.testing.assert_array_equal(normal_arrays[name], shifted_arrays[name])
            np.testing.assert_array_equal(nm.opt.gravity, sm.opt.gravity)
            changed = np.flatnonzero(nm.dof_damping != sm.dof_damping)
            expected = nm.joint("bthigh").id
            if changed.tolist() != [expected]:
                raise AssertionError("Unexpected damping entries changed")
            for key, value in zip(arrays, (pre[0], pre[1], actions[index], successors[0], successors[1],
                                           states[index], readbacks[0], readbacks[1])):
                arrays[key].append(value)
    finally:
        nominal.close()
        shifted.close()
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    metadata = dict(environment_id="HalfCheetah-v5", parameter="bthigh_damping", severity=2.,
                    nominal_parameter=base, source_bank=str(args.source_bank.resolve()),
                    source_bank_sha256=args.source_sha256, source_index_sha256=index_sha,
                    source_manifest_sha256=source_manifest_sha,
                    source_indices=indices.tolist(), seed=args.seed)
    validate_arrays(arrays, metadata)
    if file_sha256(args.source_bank) != args.source_sha256:
        raise ValueError("Source bank changed during collection")
    if index_sha is not None and file_sha256(index_path) != index_sha:
        raise ValueError("Source index changed during collection")
    if source_manifest_sha is not None and file_sha256(source_manifest_path) != source_manifest_sha:
        raise ValueError("Source manifest changed during collection")
    args.output.mkdir(parents=True, exist_ok=False)
    bank = args.output / "paired_transitions.npz"
    np.savez_compressed(bank, **arrays, metadata=json.dumps(metadata, sort_keys=True))
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() != "Darwin":
        peak_rss *= 1024
    manifest = dict(status="PASS", bank_sha256=file_sha256(bank), source_bank_sha256=args.source_sha256,
                    source_script_sha256=file_sha256(Path(__file__)), samples=len(indices), metadata=metadata,
                    wall_seconds=time.perf_counter()-started, peak_rss_bytes=peak_rss)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    from research.dynamics_shift.paired_bank import load_paired_bank
    load_paired_bank(bank, manifest["bank_sha256"], manifest=args.output / "manifest.json")
    print(args.output)


if __name__ == "__main__":
    main()

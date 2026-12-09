"""Generate one-step physical pairs from identical HalfCheetah simulator states."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


RATIOS = (0.5, 0.75, 1.25, 1.5, 2.0)
FAMILIES = ("torso_mass", "bthigh_damping")


def conditions():
    return [(family, ratio) for family in FAMILIES for ratio in RATIOS]


def _snapshot(env):
    import numpy as np
    native = env.unwrapped
    data = native.data
    return dict(qpos=data.qpos.copy(), qvel=data.qvel.copy(),
                act=data.act.copy(), time=float(data.time),
                warmstart=data.qacc_warmstart.copy(), ctrl=data.ctrl.copy(),
                rng=deepcopy(native.np_random.bit_generator.state))


def _restore(env, state):
    import mujoco
    native = env.unwrapped
    native.set_state(state["qpos"], state["qvel"])
    data = native.data
    data.act[:] = state["act"]
    data.time = state["time"]
    data.qacc_warmstart[:] = state["warmstart"]
    data.ctrl[:] = state["ctrl"]
    native.np_random.bit_generator.state = deepcopy(state["rng"])
    mujoco.mj_forward(native.model, data)


def _source_states(parameter, ratio, fit_count, test_count, seed):
    import numpy as np
    from envs.nsgym.severity import SeverityHalfCheetah

    records = []
    for split, count, source_seed in (("fit", fit_count, seed),
                                      ("heldout", test_count, seed + 100_000)):
        env = SeverityHalfCheetah(parameter=parameter, severity=ratio,
                                  schedule="fixed", seed=source_seed,
                                  max_episode_steps=max(1000, count + 1))
        rng = np.random.default_rng(source_seed + 7)
        try:
            observation, _ = env.reset(seed=source_seed)
            for index in range(count):
                action = rng.uniform(-0.8, 0.8, size=env.action_space.shape).astype(np.float32)
                state = _snapshot(env)
                next_observation, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    raise RuntimeError(f"Source trajectory ended before {count} steps")
                records.append(dict(split=split, source_seed=source_seed,
                                    source_step=index, state=state,
                                    observation=observation.copy(), action=action,
                                    next_observation=next_observation.copy()))
                observation = next_observation
        finally:
            env.close()
    return records


def _paired_step(env, state, action, source_observation):
    import numpy as np
    env.reset(seed=0)
    _restore(env, state)
    before = env.unwrapped._get_obs()
    if not np.allclose(before, source_observation, rtol=0, atol=1e-7):
        raise AssertionError("Restored simulator observation differs from source")
    next_obs, _, _, _, _ = env.step(action)
    return next_obs, np.concatenate((env.unwrapped.data.qpos.copy(),
                                     env.unwrapped.data.qvel.copy())), env.readback()


def collect(*, fit_count=32, test_count=64, magnitudes=(0.01, 0.05, 0.10), seed=880_000,
            include_zero_check=True):
    """Return paired arrays; fit/heldout use disjoint source trajectories."""
    import numpy as np
    from envs.nsgym.severity import SeverityHalfCheetah

    if fit_count < 1 or test_count < 1 or any(x <= 0 for x in magnitudes):
        raise ValueError("Invalid physical-pair sample counts or log-ratio magnitudes")
    rows = []
    for ci, (parameter, ratio) in enumerate(conditions()):
        samples = _source_states(parameter, ratio, fit_count, test_count, seed + ci * 1_000)
        for eta in ([0.0] if include_zero_check else []) + [sign * magnitude for magnitude in magnitudes for sign in (-1, 1)]:
            shifted_ratio = ratio * math.exp(eta)
            base = SeverityHalfCheetah(parameter=parameter, severity=ratio,
                                       schedule="fixed", seed=0)
            shifted = SeverityHalfCheetah(parameter=parameter, severity=shifted_ratio,
                                          schedule="fixed", seed=0)
            try:
                for sample in samples:
                    b_obs, b_state, b_value = _paired_step(base, sample["state"], sample["action"], sample["observation"])
                    s_obs, s_state, s_value = _paired_step(shifted, sample["state"], sample["action"], sample["observation"])
                    if not np.allclose(b_obs, sample["next_observation"], rtol=0, atol=1e-6):
                        raise AssertionError("Base replay differs from saved source transition")
                    if eta == 0 and not np.allclose(b_obs, s_obs, rtol=0, atol=1e-6):
                        raise AssertionError("Zero physical perturbation changed transition")
                    rows.append(dict(parameter=parameter, ratio=ratio, eta=eta,
                                     shifted_ratio=shifted_ratio, split=sample["split"],
                                     source_seed=sample["source_seed"], source_step=sample["source_step"],
                                     observation=sample["observation"], action=sample["action"],
                                     next_base=b_obs, next_shifted=s_obs,
                                     physical_base=b_state, physical_shifted=s_state,
                                     base_parameter=b_value, shifted_parameter=s_value))
            finally:
                base.close()
                shifted.close()
    return rows


def save(path, rows):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("observation", "action", "next_base", "next_shifted",
              "physical_base", "physical_shifted")
    metadata = ("parameter", "ratio", "eta", "shifted_ratio", "split",
                "source_seed", "source_step", "base_parameter", "shifted_parameter")
    data = {field: np.stack([row[field] for row in rows]) for field in fields}
    data.update({field: np.asarray([row[field] for row in rows]) for field in metadata})
    np.savez_compressed(path, **data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key].copy() for key in file.files}


def split_indices(data, *, parameter, ratio, eta, split):
    import numpy as np
    return np.flatnonzero((data["parameter"] == parameter) &
                          np.isclose(data["ratio"], ratio) &
                          np.isclose(data["eta"], eta) &
                          (data["split"] == split))


def assert_no_leakage(data):
    identities = {}
    for parameter, ratio in conditions():
        fit = set(data["source_seed"][(data["parameter"] == parameter) &
                                          (data["split"] == "fit")].tolist())
        heldout = set(data["source_seed"][(data["parameter"] == parameter) &
                                              (data["split"] == "heldout")].tolist())
        if fit & heldout:
            raise AssertionError(f"Fit/heldout source leakage: {parameter} {ratio}")
        identities[f"{parameter}-k{ratio:g}"] = dict(fit_seeds=sorted(fit), heldout_seeds=sorted(heldout))
    return identities

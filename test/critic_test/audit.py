"""Reproducible source and local-asset audit, without importing ML packages."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "outputs"


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _config(path):
    """Read only literal top-level scalar YAML settings relevant to this audit."""
    values = {}
    for line in path.read_text().splitlines():
        if line and not line[0].isspace() and ":" in line and not line.startswith("#"):
            key, value = line.split(":", 1)
            value = value.split(" #", 1)[0].strip()
            if value and value != "???":
                values[key] = value
    return values


def _asset(path):
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    if not candidate.is_file():
        return None
    # Full checkpoint hashing can be requested after the fast smoke. It may
    # read many gigabytes on a network filesystem.
    return {"path": str(candidate),
            "sha256": _hash(candidate) if os.getenv("CRITIC_HASH_ASSETS") == "1" else None,
            "hash_status": "computed" if os.getenv("CRITIC_HASH_ASSETS") == "1" else "not_run"}


def _existing(paths):
    return [entry for path in paths if (entry := _asset(path)) is not None]


def run():
    core = (ROOT/"tdmpc2/tdmpc2.py").read_text()
    model = (ROOT/"tdmpc2/common/world_model.py").read_text()
    math = (ROOT/"tdmpc2/common/math.py").read_text()
    adaptation = (ROOT/"tdmpc2/research/dynamics_shift/dynamics_critic.py").read_text()
    base = _config(ROOT/"tdmpc2/config.yaml")
    nominal = _config(ROOT/"experiments/nsgym/configs/train_nominal.yaml")
    required = {
        "planner_avg_pair": "return_type='avg'" in core,
        "td_target_target_min_pair": "return_type='min', target=True" in core,
        "td_target_repository_reused_by_adaptation": "self.agent._td_target(next_z, reward, terminal, None)" in adaptation,
        "categorical_two_hot": "math.soft_ce(qs_unbind_unbind, td_targets_unbind, self.cfg)" in core,
        "symlog_encoding": "torch.clamp(symlog(x), cfg.vmin, cfg.vmax)" in math,
        "symexp_decoding": "return symexp(x)" in math,
        "target_polyak": "self._target_Qs_params.lerp_(self._detach_Qs_params, self.cfg.tau)" in model,
        "entropy_only_in_policy_loss": "self.cfg.entropy_coef * info[\"scaled_entropy\"]" in core and "entropy_coef" not in core.split("def _td_target",1)[1].split("def _update",1)[0],
        "termination_mask": "(1-terminated)" in core,
        "policy_gaussian_tanh": "action = mean + eps * log_std.exp()" in model and "math.squash(mean, action, log_prob)" in model,
    }
    nominal_paths = [os.environ["CRITIC_NOMINAL_MODEL"]] if os.getenv("CRITIC_NOMINAL_MODEL") else [
        "results/nsgym/tdmpc2-nominal-750k/checkpoint-000750000/model.pt",
        "results/nsgym/nominal-server4-20261108-nohup-01/checkpoint-000750000/model.pt"]
    bank_paths = [os.environ["CRITIC_BANK_INDEX"]] if os.getenv("CRITIC_BANK_INDEX") else [
        "test/critic_test/outputs/raw/nominal-bank-smoke/dataset_index.json",
        "results/nsgym/physical-reference-750k/bank/dataset_index.json",
        "results/nsgym/physical-reference-750k/nonstationary-fixed/dataset_index.json"]
    snapshot_paths = [item for item in os.getenv("CRITIC_ADAPTED_SNAPSHOTS", "").split(os.pathsep) if item]
    model_files = _existing(nominal_paths)
    snapshots = _existing(snapshot_paths)
    bank_indexes = _existing(bank_paths)
    dependency_names = ("torch", "numpy", "scipy", "pandas", "matplotlib", "gymnasium", "mujoco", "ns_gym", "pytest", "yaml")
    dependencies = {name: importlib.util.find_spec(name) is not None for name in dependency_names}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    # No recursive results-tree walk. Explicit paths keep smoke bounded even
    # when the server contains thousands of large checkpoints.
    result = {
        "schema_version": 1, "git_commit": revision, "git_dirty": dirty,
        "source_checks": required,
        "architecture": {"encoder": "WorldModel._encoder", "dynamics": "WorldModel._dynamics",
                         "reward": "WorldModel._reward", "q_ensemble": "WorldModel._Qs",
                         "target_q": "WorldModel._target_Qs", "policy_prior": "WorldModel._pi"},
        "critic": {"num_q": base.get("num_q"), "num_bins": base.get("num_bins"),
                   "vmin": base.get("vmin"), "vmax": base.get("vmax"),
                   "decoding": "softmax logits -> expected symlog support -> symexp",
                   "loss": "soft_ce(two_hot(TD target))",
                   "planner_aggregation": "random two-head mean, online Q",
                   "td_aggregation": "random two-head minimum, target Q"},
        "td_target": "real reward + discount*(1-terminated)*target_Q_min(next_encoded_obs, sampled_prior_action); no entropy",
        "discount": {"formula": "clip(1- discount_denom / episode_length, discount_min, discount_max)",
                     "discount_denom": base.get("discount_denom"), "discount_min": base.get("discount_min"),
                     "discount_max": base.get("discount_max"), "nominal_episode_steps": "1000",
                     "nominal_expected": 0.995},
        "action_repeat": "HalfCheetah-v5 default frame_skip=5 MuJoCo integration steps per Gymnasium transition; verify live environment",
        "reward_transformation": "real reward in TD target; categorical encoding applies symlog to value target",
        "termination_truncation": "TD-MPC2 target masks terminated; NS-Gym TDMPC2Wrapper merges terminated or truncated for legacy step; adaptation replay records separate fields, verify evaluation objective",
        "target_update": "Polyak tau after each Q optimizer step", "tau": base.get("tau"),
        "nominal_config": {k: nominal.get(k) for k in ("steps", "seed", "device", "model_size", "horizon", "nsgym")},
        "adaptation": {name: json.loads((ROOT/f"experiments/nsgym/configs/eight_methods/{name}_10k.json").read_text()) for name in ("d1", "dh", "dq1", "dqh")},
        "seeds": json.loads((ROOT/"experiments/nsgym/configs/evaluation_seed_splits.yaml").read_text()),
        "slurm": [str(p.relative_to(ROOT)) for p in sorted((ROOT/"experiments/nsgym/scripts").glob("*.sbatch"))],
        "assets": {"model_checkpoints": model_files,
                   "adaptation_snapshots": snapshots,
                   "bank_indexes": bank_indexes},
        "dependencies": dependencies,
        "limitations": ["Saved paths mentioned in historical manifests are not local files unless listed in assets.",
                        "Static checks must be followed by runtime parity and simulator snapshot replay on a configured CUDA host."]
    }
    path = OUT/"manifests/repository_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    return result


if __name__ == "__main__":
    run()

"""Run and resume the measured E01 nominal cohort without interactive gates."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import statistics as st
import subprocess
import sys
import time

from ..audit import ROOT
from ..collect_trajectory_bank import digest
from ..common.metrics import calibration
from ..common.validation import verified_trajectory, write_result


def _call(module, *args):
    command = [sys.executable, "-m", module, *map(str, args)]
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def _passed(path):
    return path.is_file() and json.loads(path.read_text()).get("status") == "PASS"


def _aggregate(output, seeds, policies):
    rows = []
    for seed in seeds:
        for policy in policies:
            path = output / "raw" / f"{policy}-seed{seed}" / "measured_pairs.csv"
            with path.open(newline="") as stream:
                rows.extend(csv.DictReader(stream))
    target = output / "measured_pairs.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return target, len(rows)


def _cohort_summary(pairs, output):
    with pairs.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    summaries = []
    for policy in sorted({row["reference_policy"] for row in rows}):
        selected = [row for row in rows if row["reference_policy"] == policy]
        by_seed = {}
        for row in selected:
            by_seed.setdefault(int(row["evaluation_seed"]), []).append(row)
        per_seed_mae = []
        centered_pred, centered_ref = [], []
        for group in by_seed.values():
            pred = [float(row["q_online"]) for row in group]
            ref = [float(row["q_reference"]) for row in group]
            per_seed_mae.append(calibration(pred, ref)["mae"])
            centered_pred.extend(value-st.mean(pred) for value in pred)
            centered_ref.extend(value-st.mean(ref) for value in ref)
        pred = [float(row["q_online"]) for row in selected]
        ref = [float(row["q_reference"]) for row in selected]
        pooled = calibration(pred, ref)
        centered = calibration(centered_pred, centered_ref)
        rng = random.Random(20261211)
        bootstrap = sorted(st.mean(rng.choices(per_seed_mae, k=len(per_seed_mae)))
                           for _ in range(10000))
        quartiles = st.quantiles(per_seed_mae, n=4) if len(per_seed_mae) >= 2 else [None]*3
        summaries.append({"reference_policy": policy, "pretrained_seed_count": 1,
                          "evaluation_seed_count": len(by_seed), "state_action_count": len(selected),
                          "mean_seed_mae": st.mean(per_seed_mae),
                          "sd_seed_mae": st.stdev(per_seed_mae) if len(per_seed_mae)>1 else None,
                          "median_seed_mae": st.median(per_seed_mae),
                          "iqr_seed_mae": quartiles[2]-quartiles[0] if len(per_seed_mae)>1 else None,
                          "seed_bootstrap_ci_low": bootstrap[249],
                          "seed_bootstrap_ci_high": bootstrap[9749],
                          "pooled_descriptive_pearson": pooled["pearson"],
                          "seed_centered_descriptive_pearson": centered["pearson"]})
    target = output / "metrics" / "e01_cohort_summary.csv"
    target.parent.mkdir(exist_ok=True)
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return target


def run(*, checkpoint, output, seeds, policies, steps, reference_horizon, mc_samples, resume):
    checkpoint = Path(checkpoint).resolve(strict=True)
    output = Path(output).resolve()
    if not seeds or len(seeds) != len(set(seeds)) or not policies or len(policies) != len(set(policies)):
        raise ValueError("Provide distinct evaluation seeds and policies")
    if any(policy not in ("prior", "mpc") for policy in policies):
        raise ValueError("Unsupported continuation policy")
    declared = json.loads((ROOT / "experiments/nsgym/configs/evaluation_seed_splits.yaml").read_text())["evaluation"]
    if any(seed not in declared for seed in seeds):
        raise ValueError("Seeds must come from the declared evaluation split")
    if mc_samples < 2 or reference_horizon < 500:
        raise ValueError("Require measured long-horizon MC references")
    identity = {"experiment": "E01", "checkpoint": str(checkpoint),
                "seeds": seeds, "policies": policies, "steps": steps,
                "reference_horizon": reference_horizon, "mc_samples": mc_samples,
                "git_revision": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                    capture_output=True, text=True, check=True).stdout.strip(),
                "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (
                    Path(__file__).resolve(), ROOT/"test/critic_test/experiments/e01_nominal_calibration.py",
                    ROOT/"test/critic_test/validate_mc_reference.py",
                    ROOT/"test/critic_test/common/validation.py",
                    ROOT/"test/critic_test/validate_runtime.py",
                    ROOT/"test/critic_test/validate_snapshot.py",
                    ROOT/"test/critic_test/analyze.py",
                    ROOT/"test/critic_test/common/metrics.py",
                    ROOT/"tdmpc2/tdmpc2.py", ROOT/"tdmpc2/common/world_model.py",
                    ROOT/"tdmpc2/common/math.py")}}
    if resume:
        if json.loads((output / "manifest.json").read_text()) != identity:
            raise ValueError("Full E01 resume identity differs")
        completion = output / "completion.json"
        if _passed(completion) and (output / "measured_pairs.csv").is_file():
            return json.loads(completion.read_text())
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_result(output / "manifest.json", identity)
    started = time.perf_counter()
    for seed in seeds:
        bank = output / "banks" / f"seed{seed}"
        if not _passed(bank / "completion.json"):
            if bank.exists():
                raise RuntimeError(f"Interrupted bank needs inspection before reuse: {bank}")
            bank.parent.mkdir(parents=True, exist_ok=True)
            _call("test.critic_test.collect_trajectory_bank", "--checkpoint", checkpoint,
                  "--output", bank, "--seeds", seed, "--horizon", 1000)
        verified_trajectory(checkpoint, bank, nominal_only=True)
        validation = output / "validation"
        validation.mkdir(exist_ok=True)
        runtime = validation / f"runtime-seed{seed}.json"
        snapshot = validation / f"snapshot-seed{seed}.json"
        if not _passed(runtime):
            if runtime.exists():
                raise RuntimeError(f"Failed runtime validation needs inspection: {runtime}")
            _call("test.critic_test.validate_runtime", "--checkpoint", checkpoint,
                  "--bank", bank, "--output", runtime)
        if not _passed(snapshot):
            if snapshot.exists():
                raise RuntimeError(f"Failed snapshot validation needs inspection: {snapshot}")
            _call("test.critic_test.validate_snapshot", "--checkpoint", checkpoint,
                  "--bank", bank, "--output", snapshot, "--step", steps[0])
        for policy in policies:
            target = output / "raw" / f"{policy}-seed{seed}"
            target.parent.mkdir(exist_ok=True)
            command = ["--checkpoint", checkpoint, "--bank", bank,
                       "--runtime-validation", runtime, "--snapshot-validation", snapshot,
                       "--output", target, "--steps", *steps,
                       "--reference-horizon", reference_horizon,
                       "--mc-samples", mc_samples, "--policy", policy]
            if target.exists():
                command.append("--resume")
            _call("test.critic_test.experiments.e01_nominal_calibration", *command)
        print(f"E01 seed {seed} complete", flush=True)
    pairs, count = _aggregate(output, seeds, policies)
    _call("test.critic_test.analyze", "--records", pairs, "--output-root", output)
    cohort_summary = _cohort_summary(pairs, output)
    summary = {"status": "PASS", "experiment": "E01", "seeds": seeds,
               "policies": policies, "state_action_samples": count,
               "mc_samples_per_state": mc_samples,
               "runtime_seconds": time.perf_counter()-started,
               "measured_pairs": str(pairs),
               "cohort_summary": str(cohort_summary),
               "limitations": "One nominal pretrained checkpoint; evaluation seeds are not pretrained seeds"}
    completion = output / "completion.json"
    if completion.exists():
        if not resume:
            raise FileExistsError(completion)
        completion.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    else:
        write_result(completion, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=list(range(43000001, 43000021)))
    parser.add_argument("--policies", nargs="+", default=["prior", "mpc"])
    parser.add_argument("--steps", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--reference-horizon", type=int, default=900)
    parser.add_argument("--mc-samples", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(checkpoint=args.checkpoint, output=args.output,
        seeds=args.seeds, policies=args.policies, steps=args.steps,
        reference_horizon=args.reference_horizon, mc_samples=args.mc_samples,
        resume=args.resume), indent=2))


if __name__ == "__main__":
    main()

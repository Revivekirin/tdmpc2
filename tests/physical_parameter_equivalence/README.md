# Temporary physical-to-parameter equivalence probe

This directory is an independent, disposable research evaluation. It does not train or change existing P3 models. The existing E02 `physical_profile.csv` is an aggregate and **does not** contain same-state paired transitions. `physical_pairs.py` therefore generates only the required one-step simulator pairs.

## Design and coverage

- Ten fixed nonnominal ratios: five torso-mass and five bthigh-damping ratios. Frozen, D1-Adam, and D1-SAM final checkpoints; three adaptation seeds for each learned method.
- For each physical condition, fit and held-out source trajectories have different reset seeds and contain 32 and 64 transitions by default. Source states use random actions; each paired transition restores qpos, qvel, actuator state, time, warmstart, control and RNG before the same action. Base replay is checked against the source transition; η=0 is checked separately.
- A physical perturbation uses `shifted_ratio = base_ratio × exp(η)`, for both signs of each specified magnitude. The existing frozen encoder maps next observations to latent states. Other model components remain frozen.
- T3 optimizes only a temporary dynamics parameter vector, projected to the requested Euclidean radius. Linearized optimization uses matrix-free JVP/VJP. Nonlinear optimization uses functional parameter calls; neither writes into the checkpoint model. Fit and held-out use the same u.
- S0/S1 use a finite candidate set containing zero, the optimized u, and random radius directions. S0/S1 columns are empirical search estimates, **not certified suprema**. The exact and direct triangle inequalities are enforced numerically; S1 estimate violations are recorded.
- `F1`–`F9` are compact condition/family heatmaps with no dense scatter or cross markers. Each has a `-source.csv`. F3 reports the **actual optimized norm under a radius cap**, not the unknown minimum radius needed for equivalence.

## Server execution

Run from a clean, fixed revision on the A6000 server. The user operates the remote server. Paths are explicit arguments; outputs go to a new directory. Replace the P3 and bank roots if their local mount differs. The E02 profile CSV must already be present at the path given below; copying it is a separate input-transfer step.

```bash
cd /nfs6/jhkim/repos/tdmcp2
git fetch origin codex/physical-parameter-equivalence
git worktree add --detach /nfs6/jhkim/repos/tdmcp2-ppe origin/codex/physical-parameter-equivalence
cd /nfs6/jhkim/repos/tdmcp2-ppe
git status --short
git rev-parse HEAD

DATA=/nfs6/jhkim/repos/tdmcp2/results/nsgym/analysis/p4a-migrate-20261208-v1
OUT=/nfs6/jhkim/repos/tdmcp2/results/nsgym/analysis/physical-parameter-equivalence-v1

PYTHONPATH="$PWD/tdmpc2" python3 tests/physical_parameter_equivalence/run_probe.py plan \
  --p3-root "$DATA/e234-v3" --reuse-root "$DATA/e234-v2" \
  --nominal-checkpoint "$DATA/nominal" \
  --nominal-bank "$DATA/bank" --shifted-bank "$DATA/shifted-bank" \
  --physical-profile /nfs6/jhkim/repos/tdmcp2/results/nsgym/analysis/physical-profile-v1/physical_profile.csv \
  --output-dir "$OUT"

PYTHONPATH="$PWD/tdmpc2" python3 -m unittest -v tests/physical_parameter_equivalence/test_correctness.py
PPE_SIM_TEST=1 PYTHONPATH="$PWD/tdmpc2" python3 -m unittest -v tests/physical_parameter_equivalence/test_correctness.py

CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/tdmpc2" \
  python3 tests/physical_parameter_equivalence/run_probe.py run \
  --p3-root "$DATA/e234-v3" --reuse-root "$DATA/e234-v2" \
  --nominal-checkpoint "$DATA/nominal" \
  --nominal-bank "$DATA/bank" --shifted-bank "$DATA/shifted-bank" \
  --physical-profile /nfs6/jhkim/repos/tdmcp2/results/nsgym/analysis/physical-profile-v1/physical_profile.csv \
  --output-dir "$OUT" \
  --fit-count 32 --test-count 64 \
  --eta-magnitudes 0.01 0.05 0.10 --radii 0.0001 0.001 0.01
```

The full command registers 1,260 checkpoint × physical perturbation × radius jobs, plus 6,720 one-step physical pairs including η=0 checks. It can take substantial A6000 time. If measured throughput is too low, keep all ten conditions and all matched seeds while reducing magnitudes/radii/iterations **in a distinct versioned output directory**. For example `--eta-magnitudes 0.05 --radii 0.01 --iterations 15` yields 140 parameter jobs and 2,880 one-step physical pairs including η=0. These are different protocols and must not be pooled as if identical.

## Outputs and reading order

`manifest.json` records revision, budget, completion and runtime; `physical_pairs.npz` and `physical_pair_provenance.json` record the paired source bank; the six required CSVs, nine SVGs, `findings.md`, and `limitations.md` are written under `OUT`. Raw per-job JSON in `raw/` allows a matching run to resume. Read held-out coverage and κ in `equivalence_metrics.csv` first, the bound violation flags in `bound_metrics.csv` second, and matched Adam/SAM rows in `paired_contrasts.csv` third. Negative held-out coverage is valid and is not clipped.

The code reports measured values; no conclusion that flatness implies physical robustness is hard-coded. A high fit-bank coverage alone is insufficient. All figures are descriptive summaries of the chosen η/radius budget and must be read with the source CSV.

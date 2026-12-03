# P1-A diagnostics and P1-B radius sweep

## File roles

| File | Responsibility |
|---|---|
| `tdmpc2/research/dynamics_shift/predictor_update.py` | Predictor-only Adam/SAM update strategy used by the adaptation adapter and offline runs. |
| `tdmpc2/research/dynamics_shift/fixed_replay_trajectory.py` | Tape, source validation, saved snapshot interpretation, and development-only radius decisions. |
| `experiments/nsgym/scripts/run_fixed_replay_trajectory.py` | Original fixed-replay run and optional additional-radius sweep; no simulator or online runner. |
| `experiments/nsgym/scripts/analyze_fixed_replay_updates.py` | Read-only gradient/update diagnostics from completed run artifacts. |
| `tests/test_research_fixed_replay_analysis.py` | Snapshot recovery, provenance, stop-rule, and sweep figure checks. |

Historical P1 outputs remain under their existing result directory. The new source names describe their behavior without requiring readers to know the P1-A/P1-B phase labels.

## Status

- P1-A: **PASS** locally from completed P1 artifacts. Final output: `results/nsgym/p1a-gradient-update-v2/`.
- P1-B: **PASS** on server4, copied to `results/nsgym/p1b-radius-sweep-v1/`. Three additional radii completed 50 updates; the development-only stop rule prevented the planned `0.3` arm.

## P1-B observed results

The copied output contains 150 ordered update rows, 18 milestone rows, 18 predictor/optimizer snapshots, and five figures with matching manifest SHA-256 values. The saved minibatch tape matches original P1 byte for byte; checkpoint, three training episodes, four development banks, ten evaluation banks, and the reference manifest all passed hash checks. All three completed arms started from exactly the saved Adam step-0 predictor with a fresh Adam state, ended at optimizer step 50, had finite parameters/updates, and did not clip gradients.

| Arm | Development shifted H1 | Held-out nominal H1 | Held-out shifted H1 | Held-out nominal H3 | Held-out shifted H3 | Predictor gap from Adam |
|---|---:|---:|---:|---:|---:|---:|
| Stored Adam | 0.000438451 | 0.000513717 | **0.000279956** | 0.001816995 | **0.000746972** | 0 |
| SAM `0.01` | 0.000442189 | 0.000514901 | 0.000280875 | 0.001815618 | 0.000749431 | 0.037609 |
| SAM `0.03` | 0.000448822 | 0.000517286 | 0.000282826 | 0.001810464 | 0.000753650 | 0.108261 |
| SAM `0.1` | 0.000464813 | 0.000521496 | 0.000291733 | **0.001782591** | 0.000760882 | 0.315722 |

At radius `0.1`, shifted development H1 was **6.0124% worse** than stored Adam, exceeding the preregistered 5% threshold; `0.3` was therefore not run. The selected radius across original and completed SAM candidates stayed `1e-5`. The larger radii visibly changed the predictor trajectory, but shifted held-out H1/H3 worsened monotonically relative to Adam. Nominal H3 improved slightly while nominal H1 worsened. The step-50 curvature and Lanczos results are in `milestones.csv`; all recorded extreme eigenpairs passed their numerical residual criterion. These are fixed-bank prediction measurements for one training stream, not evidence about closed-loop return.

The manifest records 13.425 seconds of main-run wall time and a PyTorch GPU peak allocation of 196,741,632 bytes (187.6 MiB). Wall time excludes figure rendering; peak allocation is not total device memory use.

## P1-A: what the original artifacts identify

The original 50-step CSV contains gradient and update norms, but no per-step vectors. At step 1, the four arms share the same initial predictor, Adam state and minibatch. With no clipping, the common raw gradient is recovered from the Adam arm's first moment. For each SAM arm, its clipped second gradient is recovered from its first Adam moment. Predictor snapshots at steps 0 and 1 give the actual displacement vectors. The reconstructed gradient norms agree with the log, the fresh Adam second moments agree with the reconstructed gradients, and the fresh Adam update formula reproduces the saved predictor within `1.2e-7` maximum absolute weight error. This is a first-step vector comparison; later steps have only recorded norms and milestone parameter gaps. Exact per-step vector angles after step 1 require deterministic replay reconstruction on server4.

| Radius | Relative SAM second-gradient gap vs Adam | Relative first displacement gap vs Adam | First displacement cosine with Adam | Final predictor gap vs Adam (L2) |
|---:|---:|---:|---:|---:|
| `1e-5` | 0.00363% | 0.01047% | 0.999999995 | 0.00004445 |
| `1e-4` | 0.03702% | 0.10166% | 0.999999483 | 0.00038465 |
| `1e-3` | 0.37014% | 1.03076% | 0.999946891 | 0.00381731 |

At the first update, the relative displacement gaps are about 2.8 times the relative second-gradient gaps. The Adam update formula was checked against the snapshots; its coordinatewise preconditioning explains why a nearly parallel gradient can produce a larger relative parameter-step difference. This does not imply a useful loss difference. No original P1 arm clipped its gradients (`clip_norm=10`).

P1-A files: `first_step_vectors.csv`, `milestone_parameter_gaps.csv`, `norm_trajectories.csv`, `first_step_gradient_update.png`, `milestone_parameter_gap.png`, and a hash manifest. Generate from any verified copy of the original P1 run:

```bash
python experiments/nsgym/scripts/analyze_fixed_replay_updates.py \
  --reference-p1 results/nsgym/p1-fixed-replay-50-seed42000001-v1 \
  --output results/nsgym/p1a-gradient-update-v2
```

Use a new output directory if this command is repeated.

## P1-B: preregistered sweep

Additional raw Euclidean radii are `0.01`, `0.03`, `0.1`, `0.3`, in ascending order. The runner verifies the completed P1 manifest, nominal checkpoint hash, frozen-stream episode hashes, development/evaluation bank identities, and exact saved `50×64` minibatch tape before creating a new output. It executes only the new SAM arms. The original Adam arm is read from the completed P1 run for comparison and is not retrained. Every completed arm starts from the same nominal predictor and fresh predictor-only Adam state, performs 50 updates, and records gradients, actual displacement, development and held-out H1/H3, curvature, and gap from the saved Adam parameter state at milestones.

The stop rule is fixed before evaluation: after a full 50-update arm, do not try a larger radius when shifted or nominal **development** H1 is more than 5% worse than the stored Adam development H1, or if a nonfinite update occurs. Final radius selection minimizes shifted development H1 among the original and completed SAM radii, with a smaller radius breaking ties. Held-out banks are scored only after this selection. The failing/degraded arm remains visible in the output; an incomplete nonfinite arm is excluded from completed-arm tables and recorded in the manifest.

Run on server4 from `/nfs6/jhkim/repos/tdmcp2` in `tdmpc2-nsgym`:

```bash
python -m pytest -q tests/test_research_fixed_replay_analysis.py tests/test_research_predictor_trajectory.py tests/test_research_gradient_curvature.py
python experiments/nsgym/scripts/run_fixed_replay_trajectory.py \
  --reference-p1 results/nsgym/p1-fixed-replay-50-seed42000001-v1 \
  --additional-radii 0.01 0.03 0.1 0.3 \
  --stop-degradation 0.05 \
  --nominal results/nsgym/nominal-server4-20261108-nohup-01/checkpoint-000750000 \
  --fixed-run results/nsgym/dynamics-only-750k-v1/runs/fixed-frozen/bthigh_damping-k2-frozen-seed42000001 \
  --physical-root results/nsgym/physical-severity-750k-v1/physical \
  --heldout-root results/nsgym/physical-severity-750k-v1/frozen \
  --device cuda \
  --output results/nsgym/p1b-radius-sweep-v1
```

The output directory must not exist before the command. A completed sweep contains `updates.csv`, `milestones.csv`, `comparison_milestones.csv`, predictor/optimizer snapshots, five figures including `adam_parameter_gap.png`, and a manifest with `completed_arms`, `selected_radius`, `stop_reason` when triggered, wall time and PyTorch GPU peak allocated bytes. Figure rendering can be recovered from complete CSV/snapshots with `--render-existing --output results/nsgym/p1b-radius-sweep-v1` without repeating updates.

## Scope

These are fixed-replay predictor geometry and prediction-error measurements. They do not establish better online adaptation, closed-loop return or robustness under sequential shifts. No simulator or original TD-MPC2 engine change is part of P1-A/P1-B.

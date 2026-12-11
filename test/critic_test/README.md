# Critic recovery diagnostic

This directory is an independent diagnostic work area. It does not mutate TD-MPC2 core code or historical checkpoints. Current implementation covers a source audit, Phase 0 stage gate, exact-code critic inspection helpers, reference-return arithmetic, and offline E01–E03 descriptive analysis. E04–E08 execution, simulator snapshot replay, training interventions, statistical inference, and paper figures require a validated runtime backend and are **not implemented or run**.

## Local smoke

```bash
bash test/critic_test/scripts/run_smoke.sh
```

This writes `outputs/manifests/repository_audit.json`, `outputs/metrics/implementation_checks.json`, `outputs/reports/phase0_validation.md`, and `outputs/metrics/experiment_status.json`. Static source checks passing do not count as runtime Phase 0 validation. Pilot and full scripts exit with status 2 until Phase 0 passes; they cannot quietly produce empty figures.

The smoke audit probes only two known nominal paths and two known bank-index paths. It does not recursively scan or hash the server's checkpoint tree. For other locations, set `CRITIC_NOMINAL_MODEL` and `CRITIC_BANK_INDEX` to explicit paths. Optionally set `CRITIC_ADAPTED_SNAPSHOTS` to a colon-separated list of exact snapshot paths. `CRITIC_HASH_ASSETS=1` performs SHA-256 only for these selected files; leave it unset for a fast availability check.

## Measured E01–E03 records

Run the offline analysis only with real, provenance-tagged paired measurements:

```bash
python -m test.critic_test.analyze --records /absolute/path/measured_critic_pairs.csv
python -m test.critic_test.visualization.plot_measured
```

CSV fields: `experiment_id,condition_id,shift_type,shift_ratio,adaptation_seed,evaluation_seed,trajectory_id,snapshot_id,checkpoint_id,reference_policy,reference_objective,reference_horizon,method,evaluation_mode,q_online,q_reference,checkpoint_sha256,bank_sha256`; optional `candidate_set_id`. `evaluation_mode` is `native` or `matched_state`. The analysis does not collect data. Each output row retains condition, adaptation seed, evaluation seed, reference policy, and objective. E02 matched-state recovery requires equal snapshot ID sets. Even then, provenance and simulator replay must be validated before causal interpretation. Calibration and rank correlations are descriptive. Trajectory windows are not independent statistical replicates.

## Runtime prerequisites and gates

Use the existing NS-Gym/CUDA environment and provide the nominal 750k checkpoint, audited adaptation snapshots, and an indexed evaluation bank. The current checkout contains only historical metadata for these assets. Validate checkpoint hashes, exact Q decoding and TD target parity, simulator state restoration, physics parameters, elapsed step, wrapper and RNG state, planner state, and reference objective before any full run. A frozen-policy or MPC continuation return is not automatically the same objective as the repository TD target. The existing policy entropy coefficient is in the policy loss, not the TD target. Keep finite-horizon and terminal-bootstrap references separate.

The repository's `experiments/nsgym/CHECKPOINT_AUDIT.md` documents server-side checkpoint inventory and existing read-only bank validation commands. The scripts here do not infer a 750k checkpoint from a manifest path or invent missing adaptation milestones. Use the existing Slurm pattern with cluster-specific resource flags after the validation backend is implemented.

When no indexed trajectory bank exists, `python -m test.critic_test.collect_trajectory_bank --checkpoint CHECKPOINT_DIR --output NEW_DIR --seeds 43000001 --horizon 1000 --dry-run` checks the nominal checkpoint hash and prints a plan. Removing `--dry-run` collects frozen-MPC observations, actions and rewards in a fresh directory with `dataset_index.json`, manifest and completion records. This is a trajectory bank for prediction and native state sampling only. It contains **no restorable simulator snapshots** and is **not** an MC reference bank. Its creation does not pass Phase 0 snapshot replay or unlock pilot/full execution.

After collection, `python -m test.critic_test.validate_runtime --checkpoint CHECKPOINT_DIR --bank BANK_DIR --output NEW_RUNTIME_REPORT.json` verifies actual model logits, decoded Q aggregation bounds, direct repository TD target parity and exact-seed fixed-action environment replay. This is narrower than arbitrary simulator snapshot restoration. It does not establish MC continuation equivalence or unlock pilot/full execution.

If the validated bank and runtime report use the default `nominal-bank-smoke` and `runtime_smoke.json` paths, rerunning the smoke records accepted TD-target and fixed-action replay checks as `PASS`, decoder parity as `PARTIAL`, and Phase 0 overall as `PARTIAL`. The runtime report is accepted only when its checkpoint metadata hash and bank-index hash still match. Pilot/full remain blocked.

`python -m test.critic_test.validate_snapshot --checkpoint CHECKPOINT_DIR --bank BANK_DIR --output NEW_SNAPSHOT_REPORT.json --step 5` checks same-condition nominal restoration at a mid-trajectory point. It captures qpos/qvel, physics parameters, elapsed/wrapper time, simulator/action/Torch RNG, and planner mean, advances a second environment under different actions, restores the captured state, then compares the remaining trajectory. This tests physical-state restoration at the same schedule time. Cross-condition restoration and MC continuation remain separate gates.

`python -m test.critic_test.validate_cross_condition --checkpoint CHECKPOINT_DIR --bank BANK_DIR --output NEW_CROSS_REPORT.json --step 5 --parameter torso_mass --severity 1.5 --continuation-steps 3` starts two fixed-shift environments at the same elapsed step, copies the nominal physical/RNG/planner state into them while retaining their shifted parameter, and checks that the subsequent shifted trajectory is reproducible. Its first reward difference is a measured diagnostic for that one matched state and action, not an estimate of value recovery or a Monte Carlo reference.

`python -m test.critic_test.validate_mc_reference --checkpoint CHECKPOINT_DIR --bank BANK_DIR --output NEW_MC_REPORT.json --step 5 --reference-horizon 3 --mc-samples 4 --policy prior` verifies the mechanics of repeated finite-horizon MC continuation from a common restored state and first action. It repeats one continuation seed for replay parity, then uses independent seeds. `--policy mpc` uses the frozen MPC continuation; `--parameter torso_mass --severity 1.5` applies a fixed matched-state intervention. These short-horizon returns are explicitly **not** calibrated references for the infinite-horizon critic, and no TD-objective alignment is inferred.

The same MC validation now also saves a distinct terminal-bootstrap return using the repository's exact `_td_target` with zero immediate reward at the horizon. A true termination masks this bootstrap; truncation does not, matching the code's `terminated` mask. This is a TD-style n-step target diagnostic, not an independent MC estimate of long-horizon value. Keep its reported mean and standard error separate from the finite-horizon reward sum.

## E01 nominal pilot

`python -m test.critic_test.experiments.e01_nominal_calibration` requires a newly collected **1000-step** nominal bank containing one complete trajectory and runtime/snapshot PASS reports produced against that same bank. Its default pilot compares two snapshots (steps 50 and 100) with a common 900-step horizon and four MC continuations per snapshot. It writes raw rollout JSON, `measured_pairs.csv`, and completion status to a fresh output directory. `--resume` skips verified completed rollout records. This is a descriptive single-trajectory pilot; the many states and MC rollouts are not independent pretrained seeds. Run the separate `analyze` command on `measured_pairs.csv` for calibration metrics. A 20-step bank is explicitly rejected.

`python -m test.critic_test.experiments.run_e01_full --checkpoint CHECKPOINT_DIR --output NEW_OUTPUT_DIR` runs the declared 20 evaluation seeds, both frozen prior and frozen MPC continuations, 64 MC samples per state, and the shared 900-step reference horizon. It collects each seed's full nominal trajectory and performs matching runtime/snapshot checks automatically, then invokes the existing E01 measurement and offline aggregation. Repeating the same command with `--resume` continues completed seeds and state rollouts. The command is long-running and writes only under its new output directory plus metrics there; plotting remains a separate command using `--output-root NEW_OUTPUT_DIR`. This is the E01 nominal cohort, not E02–E08 or multiple pretrained seeds.

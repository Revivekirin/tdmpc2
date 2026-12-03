# P0/P1 fixed replay predictor experiment

## Status

- P0: **PASS** for CPU numerical fixtures and historical Adam parity.
- P1 implementation and input preflight: **PASS**. Actual nominal WorldModel trajectory: **NOT_RUN** on this Mac because the available Torch environment lacks `tensordict`; no GPU memory or full-model wall time is claimed.

## Protocol

The shared strategy is `predictor_step` in `tdmpc2/research/dynamics_shift/predictor_update.py`. `DynamicsAdaptation` defaults to `adam` and accepts `update_strategy="sam_adam", sam_radius=<raw Euclidean radius>` for a later online experiment. The default historical configuration is unchanged. A SAM step evaluates the same replay batch twice, restores the unperturbed predictor exactly, clips the second gradient, and advances Adam once. Radius zero follows the Adam branch.

The bounded P1 command uses the frozen damping×2 stream at adaptation seed 42000001. A single Python `random.Random(42000001)` tape of 50 ordered batches of 64 indices uses without-replacement sampling inside each batch, matching `AdaptationReplayBuffer.sample`. Arms are Adam and SAM+Adam at raw radii `1e-5`, `1e-4`, `1e-3`. The selection rule, fixed before seeing evaluation losses, minimizes shifted development H1 at update 50, with smaller radius breaking ties. Development uses physical probe seed 41000002 and 41000003, source step 0, damping×1 and ×2. Final evaluation uses frozen banks seed 43000012–43000016, condition 02 (nominal) and 05 (shifted). The script selects the radius before loading or scoring final held-out bank tensors.

Milestones are 0, 1, 5, 10, 25 and 50. HVP/Lanczos runs only at 0, 10 and 50 on a fixed shifted development probe. No dense Hessian is formed. H1 and H3 use fixed encoder real targets and no simulator. Curvature and Taylor values are local to the development probe; held-out curves are prediction errors only. Snapshots contain predictor and optimizer state. Outputs include `updates.csv`, `milestones.csv`, four separate figure files (parameter geometry, training loss, held-out loss and development curvature), `manifest.json` and `minibatch_tape.npy` in a **new** output directory.

## Verified input provenance

Local SHA-256 preflight passed for nominal `model.pt` and `optimizers.pt` against checkpoint metadata, all three frozen training episodes, four development physical probes, and ten held-out frozen banks against their indexes. The three training files contain 1000 aligned transitions each, for 3000 total. Training file hashes, in episode order:

```
64d9f7a0cd1964fecf3bfe6ff7b72b539f0ba5d384d2a5884ade6c9201d669ce
aa1634eafc010f7c19961f88f3e9065e5d21e81d872123e8aed77ac17dc82bf6
c38ccd60d2eed39612ab32ecfc00fac27ceb805c15cd0ca00e90ab7fed6bfad2
```

The deterministic tape has shape `(50, 64)` and raw little-endian int32 byte SHA-256 `5022131085722c25e566e3846a5406945673afbc97bae01d6f15406008278b47`. The nominal checkpoint model SHA-256 recorded by the frozen stream is `f44afd1992e194fd0d70b766398de7ad3d0ca880c55b46e3b8c34ad9dade013b`.

## Execute on server4

From `/nfs6/jhkim/repos/tdmcp2` in the `tdmpc2-nsgym` environment, first verify the requirements and then run the bounded experiment:

```bash
python -c 'import torch, tensordict, numpy, matplotlib; print(torch.__version__, torch.cuda.is_available())'
python -m pytest -q tests/test_research_predictor_trajectory.py tests/test_research_gradient_curvature.py tests/test_dynamics_shift.py tests/test_golden_checkpoint_compatibility.py tests/test_research_flatness_followups.py
python experiments/nsgym/scripts/run_fixed_replay_trajectory.py \
  --nominal results/nsgym/nominal-server4-20261108-nohup-01/checkpoint-000750000 \
  --fixed-run results/nsgym/dynamics-only-750k-v1/runs/fixed-frozen/bthigh_damping-k2-frozen-seed42000001 \
  --physical-root results/nsgym/physical-severity-750k-v1/physical \
  --heldout-root results/nsgym/physical-severity-750k-v1/frozen \
  --device cuda \
  --output results/nsgym/p1-fixed-replay-50-seed42000001-v1
```

Use a new output directory for another run. A completed `manifest.json` must say `"status": "PASS"` and contain the selected radius, wall seconds and GPU peak allocated bytes. `updates.csv` must have 200 rows, `milestones.csv` 24 rows, and every arm's final optimizer step must be 50. If the command fails, the manifest remains `RUNNING` and must not be interpreted as results.

If a run completed both CSV files and all 24 snapshots but an older script failed while rendering figures, transfer the corrected script and recover the **same** output without recomputing updates:

```bash
python experiments/nsgym/scripts/run_fixed_replay_trajectory.py \
  --render-existing \
  --output results/nsgym/p1-fixed-replay-50-seed42000001-v1
```

This mode verifies 200 ordered updates, 24 milestone records, optimizer step counts, snapshots and the saved tape file hash before plotting. It writes four figure SHA-256 values to the manifest and marks `PASS` only after plotting finishes.

## Interpretation and next step

The current CPU fixture confirms local optimizer mathematics, not a benefit of any SAM radius on HalfCheetah. After server execution, inspect the four H1/H3 curves together with update directions, curvature and Taylor residuals. A radius may lower fixed-bank prediction loss without improving closed-loop return. Subsequent online Adam-TTA versus SAM-TTA should use the selected radius as a preregistered candidate, matched replay/schedule and seeds, and a separate held-out control evaluation. This task does not run that experiment.

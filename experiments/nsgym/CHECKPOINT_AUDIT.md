# Historical checkpoint audit and evaluation planning

## Research scope

E02 Physical Dynamics Shift baseline characterization is
`COMPLETED_BASELINE_CHARACTERIZATION`. Reuse
`results/nsgym/analysis/physical-profile-v1/physical_profile.csv` and its four
existing SVG figures. Do not rerun the Frozen control evaluation or physical
probe for this checkpoint integration work. The source tables are separate
cohorts; see the physical-profile manifest for provenance and interpretation.

The representative `torso_mass=1.5`, adaptation-seed `42000001` cohort has 29
saved checkpoints. A targeted CPU weights-only load validation against the
nominal 750k reference passed for all 29 byte-matched local files, with 28
adaptation parent hashes matching the nominal reference. The original server
audit remains unchanged; load results are in the separate
`checkpoint-catalog-load-v1` artifact. This does not establish runtime
control, prediction, or geometry results for those checkpoints.

## Checkpoint availability

The inventory and coverage tables describe checkpoints that actually exist.
The following adaptation variants have not been trained yet and therefore have
no checkpoints to audit or evaluate:

- Multi-step dynamics-only adaptation.
- Multi-step dynamics-only adaptation with SAM.
- Multi-step dynamics-and-Q adaptation with SAM.

Do not count these planned variants as missing checkpoints, failed runs, or zero
performance. Existing multi-step dynamics-and-Q objective-matrix checkpoints
are separate experiments; they do not establish availability of the three
variants above. `MISSING_SNAPSHOT` applies only when an existing run manifest
declares a snapshot budget but the corresponding file is absent.

The static audit is read-only and runs without PyTorch, CUDA, or MuJoCo. Run from
the repository root:

    python scripts/audit_nsgym_checkpoints.py --results-root results/nsgym --output-dir /tmp/nsgym-checkpoint-audit

Use a fresh output path. The CLI refuses an existing directory. The full local
results tree is large; choose a subdirectory for a quick inspection. The audit
records SHA-256, logical and resolved paths, method and budget fields when the
saved metadata supports them, run completion status, and explicit issues.
Historical runner source hashes are provenance, not a failure condition.
Missing recorded hashes produce UNVERIFIED.
Such snapshots are LOAD_REQUIRED for evaluation planning until a trusted
nominal reference passes the optional load audit. Static UNVERIFIED does not
turn into a claim that the historical run completed.

Optional load inspection requires PyTorch:

    python scripts/audit_nsgym_checkpoints.py --results-root results/nsgym/dynamics-q-750k-v1/runs --output-dir /tmp/nsgym-load-audit --validate-load --device cpu

It first attempts weights-only loading. Legacy pickle loading is available only
with the explicit --allow-legacy-pickle flag and only for trusted inputs.
The load inspection checks deserialization, required model modules, and finite
tensors. Adapter-only Dynamics-only snapshots require --reference-model to
reconstruct their full model state. With a reference, the audit also compares
state-dict keys, tensor shapes and dtypes, and frozen modules. Compatibility
with a freshly constructed TD-MPC2 model remains unverified until CUDA
evaluation runs.

The evaluation CLI consumes the audit inventory. CPU dry-run creates a plan:

    python scripts/evaluate_nsgym_checkpoints.py --inventory /tmp/nsgym-checkpoint-audit/checkpoint_inventory.json --config experiments/nsgym/configs/checkpoint_evaluation.example.json --output-dir /tmp/nsgym-evaluation-plan --dry-run

The example protocol selects a small method/seed set and is not a validated
scientific evaluation protocol. All dry-run jobs remain NOT_RUN. Selected
HalfCheetah nominal/fixed control execution is available on a configured
CUDA/NS-Gym server with an explicit nominal checkpoint:

    python scripts/evaluate_nsgym_checkpoints.py --inventory /tmp/nsgym-checkpoint-audit/checkpoint_inventory.json --config experiments/nsgym/configs/checkpoint_evaluation.example.json --output-dir /tmp/nsgym-control-evaluation --metrics control --device cuda --nominal-checkpoint results/nsgym/nominal-server4-20261108-nohup-01/checkpoint-000750000

Interrupted control execution can reuse matching job IDs with --resume. This
control backend has not been run on a CUDA/NS-Gym host in this workspace.
The protocol's comparison_group must identify one intentionally matched cohort.
Without it, each checkpoint is summarized separately; duplicate paired
identities raise an error instead of being silently pooled.
Fixed-bank prediction execution is also available with --metrics prediction
--device cuda --bank-dir PATH --nominal-checkpoint PATH. Bank file SHA-256 and
seed enter each job identity. The existing physical reference bank was
validated locally, but prediction execution has not run on CUDA here.
Latent MSE across checkpoints with different encoders, including Full Joint,
cannot be interpreted as a directly comparable quantity without a matched
representation protocol.
Physical historical-summary reuse and checkpoint geometry evaluation are
available through separate commands below. Parameter perturbation, value,
planning, and module swapping execution backends remain NOT_RUN. Geometry
requires a CUDA checkpoint smoke test before interpreting its results. The
plot command renders observed checkpoint
coverage and, when control or prediction summaries exist, their measured points:

    python scripts/plot_nsgym_evaluation.py --input-dir /tmp/nsgym-evaluation-plan --output-dir /tmp/nsgym-coverage-figures

No return, prediction, or robustness figure is generated without measured
evaluation records of the corresponding type. The same commands work on Linux
with absolute server paths
for --results-root and output directories.

## Integration review after a server evaluation

Keep the source audit unchanged while copying it into a permanent analysis run.
This command checks the audit schema and files, copies all artifacts, and
verifies every copied file SHA-256:

    python scripts/review_nsgym_audit.py --audit-dir /tmp/nsgym-audit-next --output-dir results/nsgym/analysis/audit-review-v1

It writes `inventory/`, `relocation_manifest.json`, and `audit_review/` with
reason frequencies, metadata coverage, and conservative independent eligibility
fields. In particular, a static PASS is not presented as a model load PASS.
The review never overwrites the original inventory.

Verify an existing control/prediction run against the relocated inventory. The
review rehashes source checkpoints and bank files, checks protocol and raw job
identity, and reports actual returns, discounted returns, physical readback,
H1/H3 errors, seeds, sample counts, and any missing records:

    python scripts/review_nsgym_evaluation.py --evaluation-dir results/nsgym/analysis/nsgym-eval-dq-torso-1p5-seed1 --inventory results/nsgym/analysis/audit-review-v1/inventory/checkpoint_inventory.json --output-dir results/nsgym/analysis/evaluation-review-v1

After relocation, the original `audit_reference.json` may still contain the
old `/tmp` path. The `--inventory` option verifies the supplied file hash
against that original reference without editing historical provenance:

    python scripts/plot_nsgym_evaluation.py --input-dir results/nsgym/analysis/nsgym-eval-dq-torso-1p5-seed1 --inventory results/nsgym/analysis/audit-review-v1/inventory/checkpoint_inventory.json --output-dir results/nsgym/analysis/pilot-figures-v1

Existing physical-severity tables can be reconciled separately. The output
explicitly labels those source tables as distinct cohorts, not paired
trajectories:

    python scripts/analyze_nsgym_physical.py --reference-root results/nsgym/physical-reference-750k --output-dir results/nsgym/analysis/physical-profile-v1

For a one-bank, one-checkpoint geometry smoke, first use `--dry-run`, then a
fresh output path without `--dry-run`. The source checkout containing this
geometry backend must be synchronized to the server first:

    python scripts/evaluate_nsgym_checkpoints.py --inventory results/nsgym/analysis/audit-review-v1/inventory/checkpoint_inventory.json --config experiments/nsgym/configs/checkpoint_evaluation.example.json --output-dir results/nsgym/analysis/geometry-smoke-plan-v1 --dry-run --metrics geometry --bank-dir results/nsgym/physical-reference-750k/bank --bank-seed 41000001 --run-prefix dynamics-q-adam/runs/fixed-decision/torso_mass-k1.5-dynamics-q-seed42000001 --geometry-radii 0.0001 --geometry-directions 2 --geometry-lanczos-iterations 2

Geometry uses H1 latent MSE on a fixed bank and temporarily enables gradients
only for `_dynamics`. Its first-order sharpness output is the largest sampled
gradient-norm squared, including the unperturbed centre. Both sharpness values
are finite-search estimates. Model state is compared before and after the job.

The historical `physical-reference-750k/nonstationary-fixed` directory also
contains a completed 240-trajectory fixed-shift bank with observations and
actions. A shifted `torso_mass=1.5` smoke plan can select one bank seed without
evaluating every physical condition:

    python scripts/evaluate_nsgym_checkpoints.py --inventory results/nsgym/analysis/audit-review-v1/inventory/checkpoint_inventory.json --config experiments/nsgym/configs/checkpoint_evaluation.example.json --output-dir results/nsgym/analysis/shifted-geometry-plan-v1 --dry-run --metrics prediction,geometry --bank-dir results/nsgym/physical-reference-750k/nonstationary-fixed --bank-parameter torso_mass --bank-severity 1.5 --bank-seed 43000001 --run-prefix dynamics-q-adam/runs/fixed-decision/torso_mass-k1.5-dynamics-q-seed42000001 --geometry-radii 0.0001 --geometry-directions 2 --geometry-lanczos-iterations 2

This dry-run selects one checkpoint and two bank jobs. The historical bank is
generated by a frozen policy, so prediction errors measure that state-action
distribution. A separate nominal-bank run is needed to report nominal and
shifted prediction side by side.

## Evaluation checkpoint catalog

The explicit cohort config lists actual historical run directories for
`torso_mass=1.5`, adaptation seed `42000001`. The catalog reads the preserved
inventory and optional validated evaluation evidence; it does not open or
change checkpoint files:

    python scripts/catalog_nsgym_checkpoints.py --inventory results/nsgym/analysis/audit-review-v1/inventory/checkpoint_inventory.json --config experiments/nsgym/configs/checkpoint_catalog_torso_mass_1p5_seed1.json --evaluation-review results/nsgym/analysis/evaluation-review-v1/evaluation_review.json --output-dir results/nsgym/analysis/checkpoint-catalog-v1

`cohort_checkpoints.csv` is the exact candidate list with checkpoint IDs,
saved budgets, model hashes, parent hashes, issues and independent static/load/
real-evaluation states. `cohort_coverage.svg` is a method-by-saved-budget
matrix. `whole_inventory_by_family.csv`, `all_runs.csv` and
`whole_inventory.svg` describe the full audited tree without treating old
smoke, interrupted or alternate runs as independent methods in the selected
cohort. Gray cells indicate no saved file in this inventory, not an expected
missing checkpoint. The planned multi-step dynamics-only and multi-step SAM
variants are not included as candidate rows before training.

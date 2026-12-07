# Historical checkpoint audit and evaluation planning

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
Physical, checkpoint geometry, perturbation, value, and planning execution
backends are not yet implemented. The plot command renders observed checkpoint
coverage and, when control or prediction summaries exist, their measured points:

    python scripts/plot_nsgym_evaluation.py --input-dir /tmp/nsgym-evaluation-plan --output-dir /tmp/nsgym-coverage-figures

No return, prediction, or robustness figure is generated without measured
evaluation records of the corresponding type. The same commands work on Linux
with absolute server paths
for --results-root and output directories.

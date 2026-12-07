# NS-Gym results

Historical checkpoints, adaptation snapshots, evaluation outputs, and four
initial validation JSON files live here. Existing outputs are read-only inputs
to the checkpoint audit. Run scripts/audit_nsgym_checkpoints.py with an explicit
results root and a new output directory; it never overwrites this data.
Results remain git-ignored unless explicitly added. Back up this directory
separately from the source repository.

The multi-step dynamics-only, multi-step dynamics-only SAM, and multi-step
dynamics-and-Q SAM adaptation variants are not trained yet. No checkpoint is
expected for these variants in the current inventory. See
`experiments/nsgym/CHECKPOINT_AUDIT.md` for the distinction between a planned
variant and a missing snapshot from an existing run.

# Final-checkpoint sharpness analysis

This directory contains disposable, read-only analysis orchestration. It does not
change the TD-MPC2 engine, adaptation runner, checkpoints, or historical results.
`run_sharpness_grid.py` calls the existing single-checkpoint evaluator in
`experiments/nsgym/scripts/evaluate_cross_sharpness.py`; `analyze_sharpness.py`
checks the completed measurements and writes matched Adam/SAM tables and figures.

Run from the repository root, after the input audit and sharpness pilot pass:

```bash
PY=/home/jhkim/miniconda3/envs/tdmpc2-nsgym/bin/python
OUT=results/nsgym/cross-dynamics-value-sharpness-sbatch-v1
"$PY" -u experiments/nsgym/analysis/cross_dynamics/run_sharpness_grid.py \
  --output-root "$OUT" --device cuda
"$PY" -u experiments/nsgym/analysis/cross_dynamics/analyze_sharpness.py \
  --output-root "$OUT"
```

The first command is resumable and verifies input hashes. The second requires all
144 measurement cells and creates `analysis/sharpness/` once. Evaluation radii
are raw Euclidean model perturbation radii, separate from the SAM training radius.
The finite inner maximization budget estimates sharpness; it does not certify a
global maximum or establish closed-loop control superiority.

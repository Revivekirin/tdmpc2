# NS-Gym training and adaptation

This directory currently contains training/adaptation code, configuration, and tests. Historical analysis, held-out evaluation, plotting, and their run guides were removed. New analysis and evaluation entry points will be added separately.

Use Python 3.11 in a separate environment:

```bash
conda create -n tdmpc2-nsgym python=3.11 -y
conda activate tdmpc2-nsgym
python -m pip install -r experiments/nsgym/requirements-training.txt
```

Training entry points remain in `experiments/nsgym/scripts/`:

- `train_nominal.py`: nominal TD-MPC2 training.
- `run_dynamics_only_ttt.py`: dynamics-only adaptation, including SAM strategy.
- `run_dynamics_q.py`: dynamics and Q adaptation, including SAM strategy.
- `run_full_joint_rl.py`: full joint RL adaptation.
- `run_halfcheetah_objective_matrix.py`: HalfCheetah objective matrix adaptation.
- `run_reacher_pipeline.py`, `run_reacher_dynamics_q.py`, and `run_reacher_objective_matrix.py`: Reacher adaptation.

Existing checkpoints and results are preserved under `results/nsgym/`. Saved manifests may record historical source hashes and absolute paths; a changed runner requires a fresh smoke before a new training run. These checkpoints are not exact resumable training states.

Read-only checkpoint inspection and evaluation planning are described in
[CHECKPOINT_AUDIT.md](CHECKPOINT_AUDIT.md). They do not run adaptation training.

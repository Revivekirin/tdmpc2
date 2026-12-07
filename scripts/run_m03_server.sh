#!/usr/bin/env bash
# Run one M03 condition/seed on a pinned, clean server checkout.
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: bash scripts/run_m03_server.sh {env10k|utd10|utd5|fixed-replay|all} {torso_mass|bthigh_damping} {42000001|42000002|42000003} GPU" >&2
  exit 2
fi
stage=$1
parameter=$2
seed=$3
gpu=$4
case "$stage" in env10k|utd10|utd5|fixed-replay|all) ;; *) exit 2 ;; esac
case "$parameter" in torso_mass) severity=1.5 ;; bthigh_damping) severity=0.5 ;; *) exit 2 ;; esac
case "$seed" in 42000001|42000002|42000003) ;; *) exit 2 ;; esac

repo=$(git rev-parse --show-toplevel)
cd "$repo"
[[ -z $(git status --porcelain) ]] || { echo "M03 requires a clean, pinned revision" >&2; exit 2; }
revision=$(git rev-parse HEAD)
export PYTHONPATH="$repo/tdmpc2${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$gpu"
root=results/nsgym/m03
nominal=results/nsgym/tdmpc2-nominal-750k/checkpoint-000750000
protocol=experiments/nsgym/configs/common_training_protocol_v1.json
condition="${parameter}-k${severity}-seed${seed}"
mkdir -p "$root"
printf 'M03 revision=%s stage=%s condition=%s gpu=%s\n' "$revision" "$stage" "$condition" "$gpu"

run_d1() {
  local experiment=$1 strategy=$2 label=$3 config=$4 radius=$5
  mkdir -p "$root/$experiment/$label"
  python3 experiments/nsgym/scripts/run_dynamics_only_ttt.py run \
    --config "$repo/$config" --checkpoint "$nominal" \
    --output "$root/$experiment/$label/$condition" \
    --method decision --schedule fixed --parameter "$parameter" \
    --severity "$severity" --seed "$seed" \
    --predictor-strategy "$strategy" --sam-radius "$radius" \
    --training-protocol "$protocol"
}

run_dq() {
  local strategy=$1 label=$2 radius=$3
  mkdir -p "$root/env10k/$label"
  python3 experiments/nsgym/scripts/run_dynamics_q.py run \
    --config experiments/nsgym/configs/m03/dq_env10k.json \
    --checkpoint "$nominal" --reference results/nsgym/physical-reference-750k \
    --ttt-runs results/nsgym/dynamics-only-adam/runs/fixed-decision \
    --output "$root/env10k/$label/$condition" \
    --parameter "$parameter" --severity "$severity" --seed "$seed" \
    --predictor-strategy "$strategy" --sam-radius "$radius" \
    --training-protocol "$protocol" --gpu "$gpu" --allow-shared-gpu
}

run_fixed() {
  local source="$repo/results/nsgym/dynamics-only-adam/runs/fixed-decision/${parameter}-k${severity}-decision-seed${seed}"
  local config=experiments/nsgym/configs/m03/fixed_replay.json
  mkdir -p "$root/fixed-replay/d1-adam" "$root/fixed-replay/d1-sam"
  local adam="$root/fixed-replay/d1-adam/$condition"
  python3 experiments/nsgym/scripts/run_fixed_replay_dynamics.py \
    --config "$repo/experiments/nsgym/configs/dynamics_only_ttt.json" \
    --fixed-replay-config "$config" --training-protocol "$protocol" \
    --checkpoint "$nominal" --replay-run "$source" --output "$adam" \
    --parameter "$parameter" --severity "$severity" --seed "$seed" \
    --strategy adam
  python3 experiments/nsgym/scripts/run_fixed_replay_dynamics.py \
    --config "$repo/experiments/nsgym/configs/dynamics_only_ttt.json" \
    --fixed-replay-config "$config" --training-protocol "$protocol" \
    --checkpoint "$nominal" --replay-run "$source" \
    --output "$root/fixed-replay/d1-sam/$condition" \
    --parameter "$parameter" --severity "$severity" --seed "$seed" \
    --strategy sam_adam --sam-radius 0.01 \
    --sampling-reference "$adam/completion.json"
}

if [[ "$stage" == env10k || "$stage" == all ]]; then
  run_d1 env10k adam d1-adam experiments/nsgym/configs/m03/d1_env10k.json 0
  run_d1 env10k sam_adam d1-sam experiments/nsgym/configs/m03/d1_env10k.json 0.01
  run_dq adam dq-adam 0
  run_dq sam_adam dq-sam 0.01
fi
if [[ "$stage" == utd10 || "$stage" == all ]]; then
  run_d1 utd10 adam d1-adam experiments/nsgym/configs/m03/d1_utd10.json 0
  run_d1 utd10 sam_adam d1-sam experiments/nsgym/configs/m03/d1_utd10.json 0.01
fi
if [[ "$stage" == utd5 || "$stage" == all ]]; then
  run_d1 utd5 adam d1-adam experiments/nsgym/configs/m03/d1_utd5.json 0
  run_d1 utd5 sam_adam d1-sam experiments/nsgym/configs/m03/d1_utd5.json 0.01
fi
if [[ "$stage" == fixed-replay || "$stage" == all ]]; then
  run_fixed
fi
printf 'PASS M03 revision=%s stage=%s condition=%s\n' "$revision" "$stage" "$condition"

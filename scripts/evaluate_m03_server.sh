#!/usr/bin/env bash
# Targeted M03 checkpoint validation and one split evaluation bundle.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
[[ -z $(git status --porcelain) ]] || { echo "M03 evaluation requires a clean revision" >&2; exit 2; }
export PYTHONPATH="$repo/tdmpc2${PYTHONPATH:+:$PYTHONPATH}"
nominal=results/nsgym/tdmpc2-nominal-750k/checkpoint-000750000
audit=results/nsgym/analysis/m03-audit-v1
evalroot=results/nsgym/analysis/m03-evaluation-v1

if [[ ${1:-} == audit && $# -eq 1 ]]; then
  python3 scripts/audit_nsgym_checkpoints.py \
    --results-root results/nsgym/m03 --output-dir "$audit" \
    --validate-load --allow-legacy-pickle \
    --reference-model "$nominal/model.pt"
  exit
fi
if [[ $# -ne 4 || $1 != eval ]]; then
  echo "Usage: bash scripts/evaluate_m03_server.sh audit | eval {env10k|utd10|utd5|fixed-replay} {torso_mass|bthigh_damping} GPU" >&2
  exit 2
fi
experiment=$2
parameter=$3
gpu=$4
case "$experiment" in env10k) methods=(d1-adam d1-sam dq-adam dq-sam) ;;
  utd10|utd5|fixed-replay) methods=(d1-adam d1-sam) ;; *) exit 2 ;; esac
case "$parameter" in torso_mass) severity=1.5; suffix=torso_mass_1p5 ;;
  bthigh_damping) severity=0.5; suffix=bthigh_damping_0p5 ;; *) exit 2 ;; esac
inventory="$audit/checkpoint_inventory.json"
[[ -f "$inventory" ]] || { echo "Run the targeted M03 audit first" >&2; exit 2; }
config="experiments/nsgym/configs/m03/evaluate_${suffix}.json"
group="${experiment}-${suffix}"
prefixes=()
for method in "${methods[@]}"; do
  for seed in 42000001 42000002 42000003; do
    prefixes+=(--run-prefix "$experiment/$method/${parameter}-k${severity}-seed${seed}")
  done
done
export CUDA_VISIBLE_DEVICES="$gpu"
mkdir -p "$evalroot"
python3 scripts/evaluate_nsgym_checkpoints.py \
  --inventory "$inventory" --config "$config" \
  --output-dir "$evalroot/${group}-nominal" \
  --metrics control,prediction \
  --bank-dir results/nsgym/physical-reference-750k/bank \
  --nominal-checkpoint "$nominal" --device cuda \
  --run-method-label --comparison-group "$group" "${prefixes[@]}"
python3 scripts/evaluate_nsgym_checkpoints.py \
  --inventory "$inventory" --config "$config" \
  --output-dir "$evalroot/${group}-shifted" \
  --metrics prediction \
  --bank-dir results/nsgym/physical-reference-750k/nonstationary-fixed \
  --bank-parameter "$parameter" --bank-severity "$severity" \
  --nominal-checkpoint "$nominal" --device cuda \
  --run-method-label --comparison-group "$group" "${prefixes[@]}"
printf 'PASS M03 evaluation revision=%s group=%s\n' "$(git rev-parse HEAD)" "$group"

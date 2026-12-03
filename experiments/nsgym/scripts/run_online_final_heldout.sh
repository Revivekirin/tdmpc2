#!/usr/bin/env bash
# Evaluate only 3000-transition checkpoints. Existing historical results are read-only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python}"
RESULTS="${RESULTS:-results/nsgym}"
OUT="${1:?Pass a new versioned output directory}"
SHARD_COUNT="${SHARD_COUNT:-1}"
SHARD_INDEX="${SHARD_INDEX:-0}"
if ! [[ "$SHARD_COUNT" =~ ^[0-9]+$ && "$SHARD_INDEX" =~ ^[0-9]+$ ]] ||
   (( SHARD_COUNT < 1 || SHARD_INDEX >= SHARD_COUNT )); then
  echo "Expected SHARD_COUNT>=1 and 0<=SHARD_INDEX<SHARD_COUNT" >&2
  exit 1
fi
if [[ -e "$OUT" ]] && [[ ! -f "$OUT/final_heldout_protocol.txt" ]]; then
  echo "Refusing existing non-evaluation directory: $OUT" >&2
  exit 1
fi
mkdir -p "$OUT"
if [[ ! -f "$OUT/final_heldout_protocol.txt" ]]; then
  printf '%s\n' 'TD-MPC2 final 3000-transition held-out evaluation; seeds 43000001..43000020; no adaptation' > "$OUT/final_heldout_protocol.txt"
fi
run_new() {
  local target="$1"
  shift
  if [[ -e "$target" ]]; then
    if [[ -f "$target/completion.json" ]] && grep -q '"status": "PASS"' "$target/completion.json"; then
      echo "SKIP PASS $target"
      return
    fi
    echo "Refusing incomplete or foreign output: $target" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$target")"
  printf 'START %s %s\n' "$(date -u +%FT%TZ)" "$target"
  "$@"
  printf 'PASS %s %s\n' "$(date -u +%FT%TZ)" "$target"
}
CHECKPOINT="$RESULTS/nominal-server4-20261108-nohup-01/checkpoint-000750000"
REFERENCE="$RESULTS/physical-severity-750k-v1"
FROZEN="$REFERENCE/frozen"
TTT="$RESULTS/dynamics-only-750k-v1/runs"
SAM="$RESULTS/online-sam-grid12-v1"
DQ="$RESULTS/dynamics-q-750k-v1/runs/fixed-decision"
SEVERITIES=(0.5 0.75 1.0 1.25 1.5 2.0)
condition_index=0
for parameter in bthigh_damping torso_mass; do
  for severity in "${SEVERITIES[@]}"; do
    if (( condition_index % SHARD_COUNT != SHARD_INDEX )); then
      condition_index=$((condition_index + 1))
      continue
    fi
    condition_index=$((condition_index + 1))
    condition="${parameter}-k${severity}"
    legacy_condition="${parameter}-k${severity%.0}"
    for seed in 42000001 42000002 42000003; do
      stem="${condition}-seed${seed}"
      ds="$SAM/d-sam/$stem/${legacy_condition}-decision-seed${seed}/snapshot-0003000.pt"
      dqs="$SAM/dq-sam/$stem/${legacy_condition}-dynamics-q-seed${seed}/snapshot-0003000.pt"
      da="$TTT/fixed-decision/${legacy_condition}-decision-seed${seed}/snapshot-0003000.pt"
      dqa="$DQ/${legacy_condition}-dynamics-q-seed${seed}/snapshot-0003000.pt"
      for snapshot in "$ds" "$dqs" "$da" "$dqa"; do
        test -f "$snapshot" || { echo "Missing $snapshot" >&2; exit 1; }
      done
      run_new "$OUT/d-sam/$stem" "$PYTHON" experiments/nsgym/scripts/run_dynamics_only_ttt.py evaluate \
        --checkpoint "$CHECKPOINT" --snapshot "$ds" \
        --predictor-strategy sam_adam --sam-radius 0.01 \
        --snapshot-budgets 0 300 750 1500 2250 3000 \
        --output "$OUT/d-sam/$stem"
      run_new "$OUT/d-adam-nominal/$stem" "$PYTHON" experiments/nsgym/scripts/evaluate_online_nominal_only.py \
        --checkpoint "$CHECKPOINT" --snapshot "$da" \
        --output "$OUT/d-adam-nominal/$stem"
      for mode in shifted nominal; do
        run_new "$OUT/dq-sam/$mode/$stem" "$PYTHON" experiments/nsgym/scripts/run_dynamics_q.py evaluate-snapshot \
          --checkpoint "$CHECKPOINT" --reference "$REFERENCE" --ttt-runs "$TTT" \
          --snapshot "$dqs" --mode "$mode" --predictor-strategy sam_adam \
          --sam-radius 0.01 --snapshot-budgets 0 300 750 1500 2250 3000 \
          --allow-shared-gpu --output "$OUT/dq-sam/$mode/$stem"
      done
      run_new "$OUT/dq-adam-nominal/$stem" "$PYTHON" experiments/nsgym/scripts/run_dynamics_q.py evaluate-snapshot \
        --checkpoint "$CHECKPOINT" --reference "$REFERENCE" --ttt-runs "$TTT" \
        --snapshot "$dqa" --mode nominal --allow-shared-gpu \
        --output "$OUT/dq-adam-nominal/$stem"
      for method in D-Adam D-SAM DQ-Adam DQ-SAM; do
        case "$method" in
          D-Adam) snapshot="$da";;
          D-SAM) snapshot="$ds";;
          DQ-Adam) snapshot="$dqa";;
          DQ-SAM) snapshot="$dqs";;
        esac
        run_new "$OUT/prediction/$method/$stem" "$PYTHON" experiments/nsgym/scripts/evaluate_online_final_prediction.py \
          --checkpoint "$CHECKPOINT" --snapshot "$snapshot" --method "$method" \
          --parameter "$parameter" --severity "$severity" --adaptation-seed "$seed" \
          --frozen "$FROZEN" --output "$OUT/prediction/$method/$stem"
      done
    done
    run_new "$OUT/prediction/Frozen/$condition" "$PYTHON" experiments/nsgym/scripts/evaluate_online_final_prediction.py \
      --checkpoint "$CHECKPOINT" --method Frozen --parameter "$parameter" \
      --severity "$severity" --adaptation-seed 0 --frozen "$FROZEN" \
      --output "$OUT/prediction/Frozen/$condition"
  done
done
echo "PASS: final-checkpoint held-out shard $SHARD_INDEX/$SHARD_COUNT completed"

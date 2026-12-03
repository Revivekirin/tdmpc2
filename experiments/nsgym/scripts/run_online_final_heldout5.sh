#!/usr/bin/env bash
# Five held-out seeds, final 3000-transition snapshots, no online updates.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PYTHON="${PYTHON:-python}"
RESULTS="${RESULTS:-results/nsgym}"
OUT="${1:?Pass a new versioned five-seed output directory}"
SHARD_COUNT="${SHARD_COUNT:-1}"
SHARD_INDEX="${SHARD_INDEX:-0}"
if ! [[ "$SHARD_COUNT" =~ ^[0-9]+$ && "$SHARD_INDEX" =~ ^[0-9]+$ ]] ||
   (( SHARD_COUNT < 1 || SHARD_INDEX >= SHARD_COUNT )); then
  echo 'Expected SHARD_COUNT>=1 and 0<=SHARD_INDEX<SHARD_COUNT' >&2
  exit 1
fi
if [[ -e "$OUT" ]] && [[ ! -f "$OUT/final_heldout_5seed_protocol.txt" ]]; then
  echo "Refusing existing foreign output: $OUT" >&2
  exit 1
fi
mkdir -p "$OUT"
if [[ ! -f "$OUT/final_heldout_5seed_protocol.txt" ]]; then
  printf '%s\n' 'Exploratory final 3000-transition held-out evaluation; seeds 43000001..43000005; no adaptation' > "$OUT/final_heldout_5seed_protocol.txt"
fi
run_new() {
  local target="$1"
  shift
  if [[ -e "$target" ]]; then
    if [[ -f "$target/completion.json" ]] && grep -q '"status": "PASS"' "$target/completion.json"; then
      echo "SKIP PASS $target"
      return
    fi
    echo "Refusing incomplete output: $target" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$target")"
  printf 'START %s %s\n' "$(date -u +%FT%TZ)" "$target"
  "$@"
  printf 'PASS %s %s\n' "$(date -u +%FT%TZ)" "$target"
}
CHECKPOINT="$RESULTS/nominal-server4-20261108-nohup-01/checkpoint-000750000"
FROZEN="$RESULTS/physical-severity-750k-v1/frozen"
TTT="$RESULTS/dynamics-only-750k-v1/runs/fixed-decision"
DQ="$RESULTS/dynamics-q-750k-v1/runs/fixed-decision"
SAM="$RESULTS/online-sam-grid12-v1"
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
    legacy="${parameter}-k${severity%.0}"
    for seed in 42000001 42000002 42000003; do
      stem="${condition}-seed${seed}"
      ds="$SAM/d-sam/$stem/${legacy}-decision-seed${seed}/snapshot-0003000.pt"
      dqs="$SAM/dq-sam/$stem/${legacy}-dynamics-q-seed${seed}/snapshot-0003000.pt"
      da="$TTT/${legacy}-decision-seed${seed}/snapshot-0003000.pt"
      dqa="$DQ/${legacy}-dynamics-q-seed${seed}/snapshot-0003000.pt"
      for snapshot in "$ds" "$dqs" "$da" "$dqa"; do
        test -f "$snapshot" || { echo "Missing $snapshot" >&2; exit 1; }
      done
      for specification in "D-SAM:shifted:$ds" "D-SAM:nominal:$ds" \
                           "D-Adam:nominal:$da" "DQ-SAM:shifted:$dqs" \
                           "DQ-SAM:nominal:$dqs" "DQ-Adam:nominal:$dqa"; do
        IFS=: read -r method mode snapshot <<< "$specification"
        key="$(printf '%s' "$method" | tr '[:upper:]' '[:lower:]')"
        target="$OUT/control/$key/$mode/$stem"
        run_new "$target" "$PYTHON" experiments/nsgym/scripts/evaluate_online_selected_control.py \
          --checkpoint "$CHECKPOINT" --snapshot "$snapshot" --method "$method" \
          --mode "$mode" --evaluation-seed-count 5 --output "$target"
      done
      for specification in "D-Adam:$da" "D-SAM:$ds" "DQ-Adam:$dqa" "DQ-SAM:$dqs"; do
        IFS=: read -r method snapshot <<< "$specification"
        target="$OUT/prediction/$method/$stem"
        run_new "$target" "$PYTHON" experiments/nsgym/scripts/evaluate_online_final_prediction.py \
          --checkpoint "$CHECKPOINT" --snapshot "$snapshot" --method "$method" \
          --parameter "$parameter" --severity "$severity" --adaptation-seed "$seed" \
          --frozen "$FROZEN" --evaluation-seed-count 5 --output "$target"
      done
    done
    target="$OUT/prediction/Frozen/$condition"
    run_new "$target" "$PYTHON" experiments/nsgym/scripts/evaluate_online_final_prediction.py \
      --checkpoint "$CHECKPOINT" --method Frozen --parameter "$parameter" \
      --severity "$severity" --adaptation-seed 0 --frozen "$FROZEN" \
      --evaluation-seed-count 5 --output "$target"
  done
done
echo "PASS: exploratory five-seed final held-out shard $SHARD_INDEX/$SHARD_COUNT completed"

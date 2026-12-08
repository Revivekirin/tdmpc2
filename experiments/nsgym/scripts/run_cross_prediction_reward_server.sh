#!/usr/bin/env bash
# Read-only final checkpoint evaluation; safe to restart after interruption.
set -euo pipefail

TDMP_ROOT=/nfs6/jhkim/repos/tdmcp2
TDMP_PY=/home/jhkim/miniconda3/envs/tdmpc2-nsgym/bin/python
TDMP_OUT=${1:-$TDMP_ROOT/results/nsgym/cross-dynamics-prediction-reward-control-v1}
cd "$TDMP_ROOT"

if [[ ! -f "$TDMP_OUT/manifest.json" ]]; then
  if [[ -e "$TDMP_OUT" ]]; then
    echo "Output exists without audit manifest: $TDMP_OUT" >&2
    exit 2
  fi
  "$TDMP_PY" -u experiments/nsgym/scripts/run_cross_prediction_reward.py audit \
    --output "$TDMP_OUT"
fi

"$TDMP_PY" -u experiments/nsgym/scripts/run_cross_prediction_reward.py evaluate \
  --output "$TDMP_OUT"

if [[ -e "$TDMP_OUT/analysis" ]]; then
  echo "Analysis already exists; refusing to overwrite: $TDMP_OUT/analysis" >&2
  exit 2
fi
"$TDMP_PY" -u experiments/nsgym/scripts/analyze_cross_prediction_reward.py \
  --output "$TDMP_OUT"

"$TDMP_PY" - "$TDMP_OUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
manifest=json.loads((root/'analysis/manifest.json').read_text())
assert manifest['status']=='PASS' and manifest['completed_checkpoints']==25
assert manifest['measured_model_bank_rows']==4000
print('PASS full matched prediction/reward/control matrix')
PY

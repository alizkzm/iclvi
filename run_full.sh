#!/usr/bin/env bash
# Full: every step as in the paper.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
CFG=configs/full.yaml
LOGS=results/full/logs
mkdir -p "$LOGS"
for step in prepare_data run_pairing run_validation summarize; do
  echo "== $step"
  "$PY" -m "iclvi.$step" --config "$CFG" 2>&1 | tee -a "$LOGS/$step.log"
done

#!/usr/bin/env bash
# Pilot: every step end to end at small scale.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
CFG=configs/pilot.yaml
LOGS=results/pilot/logs
mkdir -p "$LOGS"
for step in prepare_data run_pairing run_validation summarize; do
  echo "== $step"
  "$PY" -m "iclvi.$step" --config "$CFG" 2>&1 | tee -a "$LOGS/$step.log"
done

#!/usr/bin/env bash
# Prompt intervention (configs/intervention.yaml): the pairing test and the validation under every prompt style.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
CFG=configs/intervention.yaml
LOGS=results/intervention/logs
mkdir -p "$LOGS"
"$PY" -m iclvi.prepare_data --config "$CFG" 2>&1 | tee -a "$LOGS/prepare_data.log"
for style in plain instruct indexed; do
  for step in run_pairing run_validation; do
    echo "== $step --style $style"
    "$PY" -m "iclvi.$step" --config "$CFG" --style "$style" 2>&1 | tee -a "$LOGS/${step}_$style.log"
  done
done
echo "== summarize"
"$PY" -m iclvi.summarize --config "$CFG" 2>&1 | tee -a "$LOGS/summarize.log"

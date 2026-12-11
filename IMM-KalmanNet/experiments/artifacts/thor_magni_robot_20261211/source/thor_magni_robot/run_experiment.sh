#!/usr/bin/env bash
# Existing output directories are never overwritten.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_DEVICE="${TRAIN_DEVICE:-cuda:0}"
MAGNI_RUN="${MAGNI_RUN:-runs/thor_magni_robot_reproduction}"
MAGNI_DATA="${MAGNI_DATA:-data/thor_magni_robot_v1}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -f "$MAGNI_DATA/records.npz" ]]; then
  : "${MAGNI_ZIP:?Set MAGNI_ZIP to THOR_MAGNI.zip}"
  : "${MAGNI_TOOLS:?Set MAGNI_TOOLS to official thor-magni-tools checkout}"
  "$PYTHON_BIN" thor_magni_robot/prepare.py --zip "$MAGNI_ZIP" --tools "$MAGNI_TOOLS" --output "$MAGNI_DATA"
fi
for seed in 17 29 41; do
  "$PYTHON_BIN" revision/train_causal.py --dataset thor_magni_robot --data "$MAGNI_DATA" --output "$MAGNI_RUN/models/window_seed$seed" --steps 1200 --window 10 --seed "$seed" --device "$TRAIN_DEVICE"
done
"$PYTHON_BIN" revision/train_causal.py --dataset thor_magni_robot --data "$MAGNI_DATA" --output "$MAGNI_RUN/models/frame_seed17" --steps 1200 --window 1 --seed 17 --device "$TRAIN_DEVICE"
"$PYTHON_BIN" thor_magni_robot/calibrate.py --data "$MAGNI_DATA" --output "$MAGNI_RUN/calibration.json"
for sigma in 0.02 0.05 0.10; do
  case "$sigma" in 0.02) label=02;; 0.05) label=05;; 0.10) label=10;; esac
  for seed in 17 29 41; do
    frame_args=()
    if [[ "$seed" == 17 ]]; then frame_args=(--frame "$MAGNI_RUN/models/frame_seed17/weights.pt"); fi
    "$PYTHON_BIN" thor_magni_robot/evaluate.py --data "$MAGNI_DATA" --calibration "$MAGNI_RUN/calibration.json" --checkpoint "$MAGNI_RUN/models/window_seed$seed/weights.pt" "${frame_args[@]}" --sigma "$sigma" --output "$MAGNI_RUN/evaluation/sigma${label}_seed${seed}"
  done
done
"$PYTHON_BIN" thor_magni_robot/summarize.py --runs "$MAGNI_RUN/evaluation" --output "$MAGNI_RUN/report"
"$PYTHON_BIN" thor_magni_robot/verify.py --data "$MAGNI_DATA" --runs "$MAGNI_RUN" --output "$MAGNI_RUN/report/verification.json"

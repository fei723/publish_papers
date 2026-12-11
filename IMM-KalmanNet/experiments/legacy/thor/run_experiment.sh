#!/usr/bin/env bash
# Run from any folder. Fresh run names are required: existing runs are never overwritten.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_DEVICE="${TRAIN_DEVICE:-cuda:0}"
THOR_RUN="${THOR_RUN:-runs/thor_reproduction}"
THOR_DATA="${THOR_DATA:-data/thor_processed_v1}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -f "$THOR_DATA/records.npz" ]]; then
  "$PYTHON_BIN" thor/download_data.py data/thor_6d
  "$PYTHON_BIN" thor/prepare_data.py --raw data/thor_6d --output "$THOR_DATA"
fi
for seed in 17 29 41; do
  "$PYTHON_BIN" revision/train_causal.py --dataset thor --data "$THOR_DATA" --output "$THOR_RUN/models/window_seed$seed" --steps 1200 --window 10 --seed "$seed" --device "$TRAIN_DEVICE"
done
"$PYTHON_BIN" revision/train_causal.py --dataset thor --data "$THOR_DATA" --output "$THOR_RUN/models/frame_seed17" --steps 1200 --window 1 --seed 17 --device "$TRAIN_DEVICE"
"$PYTHON_BIN" thor/calibrate.py --data "$THOR_DATA" --output "$THOR_RUN/calibration.json"
for sigma in 0.02 0.05 0.10; do
  case "$sigma" in 0.02) label=02;; 0.05) label=05;; 0.10) label=10;; esac
  for seed in 17 29 41; do
    frame_args=()
    if [[ "$seed" == 17 ]]; then frame_args=(--frame "$THOR_RUN/models/frame_seed17/weights.pt"); fi
    "$PYTHON_BIN" thor/evaluate.py --data "$THOR_DATA" --calibration "$THOR_RUN/calibration.json" --checkpoint "$THOR_RUN/models/window_seed$seed/weights.pt" "${frame_args[@]}" --sigma "$sigma" --output "$THOR_RUN/evaluation/sigma${label}_seed${seed}"
  done
done
"$PYTHON_BIN" thor/summarize.py --runs "$THOR_RUN/evaluation" --output "$THOR_RUN/report"
"$PYTHON_BIN" thor/verify.py --data "$THOR_DATA" --calibration "$THOR_RUN/calibration.json" --checkpoint "$THOR_RUN/models/window_seed17/weights.pt" --evaluation "$THOR_RUN/evaluation" --output "$THOR_RUN/report/verification.json"

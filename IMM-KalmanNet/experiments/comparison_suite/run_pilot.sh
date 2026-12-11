#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON_BIN" run_matrix.py --seeds 17 --jobs "${JOBS:-2}" --steps "${STEPS:-1000}"
"$PYTHON_BIN" select_checkpoints.py
for dataset in cvct rml mujoco; do
  "$PYTHON_BIN" run_classical.py --dataset "$dataset"
done
"$PYTHON_BIN" report.py --runs runs/selected

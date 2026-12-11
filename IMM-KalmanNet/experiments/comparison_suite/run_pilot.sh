#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN_ROOT="${RUN_ROOT:-runs}"
"$PYTHON_BIN" run_matrix.py --seeds 17 --jobs "${JOBS:-2}" --steps "${STEPS:-1000}" --run-root "$RUN_ROOT"
"$PYTHON_BIN" select_checkpoints.py --runs "$RUN_ROOT"
for dataset in cvct rml mujoco; do
  "$PYTHON_BIN" run_classical.py --dataset "$dataset" --output-root "$RUN_ROOT/selected/classical"
done
"$PYTHON_BIN" report.py --runs "$RUN_ROOT/selected"

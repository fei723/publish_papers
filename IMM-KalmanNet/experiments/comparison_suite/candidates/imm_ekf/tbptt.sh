#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=../../../.venv/bin/python
mkdir -p "$2"
"$p" -m unittest candidates.imm_ekf.test_filter candidates.imm_ekf.test_tbptt.Streaming
for seed in 17 29 41;do
  for variant in reset paired natural outage score joint gyro gps pi;do echo "$variant $seed";done
done | xargs -P "${JOBS:-27}" -n2 bash -c 'exec "$1" -m candidates.imm_ekf.tbptt "$2" "$3" "$4" "$5" > "$3/$4_$5.log" 2>&1' _ "$p" "$1" "$2"
"$p" -m candidates.imm_ekf.tbptt_report "$1" "$2"

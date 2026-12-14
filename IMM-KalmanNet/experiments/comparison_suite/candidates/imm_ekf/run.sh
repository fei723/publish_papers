#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=../../../.venv/bin/python
"$p" -m candidates.imm_ekf.bench "$2" prepare "$1"
models=(cv ct ctra imm cv_avg ct_avg ctra_avg imm_avg)
for model in "${models[@]}"; do
  for q in .035 .065 .12;do for yaw in .15 .35;do for gyro in .038 .075 .12;do echo "$model $q $yaw $gyro";done;done;done
done | xargs -P 14 -n4 "$p" -m candidates.imm_ekf.bench "$2" val > "$2/validation.log"
printf '%s\n' "${models[@]}" | xargs -P8 -n1 "$p" -m candidates.imm_ekf.bench "$2" test
for avg in 0 1; do for gyro in .038 .12; do echo "$gyro $avg";done;done | xargs -P4 -n2 "$p" -m candidates.imm_ekf.bench "$2" check
"$p" -m candidates.imm_ekf.report "$2"

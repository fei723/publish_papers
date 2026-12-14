#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$1"
for seed in 17 29 41; do
  for pair in 'cvct kl' 'cvct plain' 'cvct knet' 'cvct warm' 'corrected plain' 'corrected kl'; do
    echo "$pair $seed"
  done
done | xargs -P "${JOBS:-8}" -n3 bash -c 'exec ../../../.venv/bin/python -m candidates.immkn_v21.long "$1" "$2" "$3" "$4" > "$1/$2_$3_$4.log" 2>&1' _ "$1"

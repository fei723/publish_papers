#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=$1
mkdir -p "$root"
{
for bank in cvct speed corrected heading single; do
  for method in cal adaptive; do echo "$bank $method 0"; done
done
for seed in 17 29 41; do
  for bank in speed heading cvct corrected; do
    for method in full res; do echo "$bank $method $seed"; done
  done
done
for bank in speed heading cvct; do
  for method in r qr mix; do echo "$bank $method 17"; done
done
} | xargs -P 16 -n3 bash -c 'exec ../../../.venv/bin/python -m candidates.immkn_v21.run "$2" "$3" "$4" "$1" > "$1/$2_$3_$4.log" 2>&1' _ "$root"

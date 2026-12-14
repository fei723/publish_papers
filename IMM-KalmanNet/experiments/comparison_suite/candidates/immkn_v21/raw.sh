#!/bin/bash
# Run in the comparison_suite directory with the download directory and output root.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
p=../../../.venv/bin/python
o=$2/raw
mkdir -p "$2"
mkdir "$o"
"$p" -m candidates.immkn_v21.raw "$1" "$o" > "$2/raw.log"
"$p" -m candidates.immkn_v21.lag "$o"
"$p" -m candidates.immkn_v21.raw_plot "$o"
for seed in 17 29 41; do
  for kl in 0 .25; do echo "$seed $kl"; done
done | xargs -P "${JOBS:-6}" -n2 bash -c 'exec "$1" -m candidates.immkn_v21.raw_train "$2" "$3" "$4" > "$2/run_${3}_$4.log" 2>&1' _ "$p" "$o"
"$p" -m candidates.immkn_v21.diagnose "$o"
for seed in 17 29 41; do
  for kl in 0 .25; do echo "$seed $kl"; done
done | xargs -P "${JOBS:-6}" -n2 bash -c 'exec "$1" -m candidates.immkn_v21.raw_train "$2" "$3" "$4" --fixed-q > "$2/fixedq_${3}_$4.log" 2>&1' _ "$p" "$o"
"$p" -m candidates.immkn_v21.mode_audit "$o"

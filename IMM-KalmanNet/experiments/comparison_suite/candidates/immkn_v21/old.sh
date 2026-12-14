#!/bin/bash
set -eu
root=$1
mkdir -p "$root"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pids=()
for seed in 17 29 41; do
  ( ../../../.venv/bin/python -m candidates.immkn_persist_v1.train finetune --dataset cvct --bundle releases/mac_immkn_v2_20261214/immkn_v2/cvct/seed$seed/distill.pt --output "$root/cvct_v2_$seed" --tiers all --threads 1 --seed "$seed" --updates 1000 --eval-every 200 --batch 12 --lr 3e-5 --lr-decay cosine > "$root/cvct_v2_$seed.log" 2>&1 &&
    ../../../.venv/bin/python -m candidates.immkn_v21.long "$root" cvct v2 "$seed" > "$root/v2_eval_$seed.log" 2>&1 ) &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"

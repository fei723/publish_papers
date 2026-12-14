#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:---help} == --help || ${1:---help} == -h ]]; then
  echo 'Usage: bash scripts/run_immkn_v2.sh {distill|finetune|parity} {cvct|highd|rml|mujoco} SEED OUTPUT_ROOT'
  echo 'Optional: PYTHON_BIN, THREADS, DISTILL_STEPS, FT_UPDATES, IMMKN_INIT_BUNDLE, DRY_RUN=1'
  exit 0
fi
STAGE=${1:?stage}; DATASET=${2:?dataset}; SEED=${3:?seed}; BASE=${4:?output root}
case "$DATASET" in cvct|highd|rml|mujoco) ;; *) echo 'Unknown dataset'; exit 2;; esac
case "$STAGE" in distill|finetune|parity) ;; *) echo 'Unknown stage'; exit 2;; esac
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo 'Seed must be a nonnegative integer'; exit 2; }
if [[ -n ${PYTHON_BIN:-} ]]; then PYTHON_CMD=$PYTHON_BIN
elif [[ -x "$ROOT/../.venv/bin/python" ]]; then PYTHON_CMD="$ROOT/../.venv/bin/python"
elif [[ -x "$ROOT/../../../.venv/bin/python" ]]; then PYTHON_CMD="$ROOT/../../../.venv/bin/python"
else PYTHON_CMD=python3; fi
cd "$ROOT"
BASE=$($PYTHON_CMD -c 'import os,sys;print(os.path.abspath(sys.argv[1]))' "$BASE")
RUN="$BASE/$DATASET/seed_$SEED"
EXTRA=()
if [[ "$DATASET" == highd ]]; then RUN="$RUN/ext100"; EXTRA=(--extended); fi
FT_TAG="ft_all_${FT_UPDATES:-3000}"
case "$STAGE" in
 distill)
   DEST="$RUN"; CMD=("$PYTHON_CMD" -m candidates.immkn_persist_v1.train distill --dataset "$DATASET" --seed "$SEED" --steps "${DISTILL_STEPS:-1200}" --frames 128 --burn-in 16 --batch 8 --threads "${THREADS:-4}" "${EXTRA[@]}" --output "$DEST") ;;
 finetune)
   BUNDLE=${IMMKN_INIT_BUNDLE:-$RUN/distill.pt}; DEST="$RUN/$FT_TAG"
   CMD=("$PYTHON_CMD" -m candidates.immkn_persist_v1.train finetune --dataset "$DATASET" --seed "$SEED" --bundle "$BUNDLE" --tiers all --updates "${FT_UPDATES:-3000}" --lr 3e-5 --frames 64 --burn-in 8 --batch 16 --eval-every 50 --threads "${THREADS:-4}" "${EXTRA[@]}" --output "$DEST") ;;
 parity)
   BUNDLE=${IMMKN_INIT_BUNDLE:-$RUN/$FT_TAG/finetuned.pt}
   CMD=("$PYTHON_CMD" -m candidates.immkn_persist_v1.parity_check "$BUNDLE" "$DATASET") ;;
esac
printf 'Command:'; printf ' %q' "${CMD[@]}"; printf '\n'
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi
if [[ "$STAGE" != distill && ! -f "$BUNDLE" ]]; then echo "Missing bundle: $BUNDLE"; exit 2; fi
if [[ "$STAGE" != parity && -e "$DEST" ]]; then echo "Refusing to overwrite: $DEST"; exit 2; fi
exec "${CMD[@]}"

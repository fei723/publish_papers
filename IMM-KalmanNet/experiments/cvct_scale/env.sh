cd "$(dirname "$0")" || exit 1
export OLD="${OLD:-$PWD/../../../../publish_papers_core_full_20261211/IMM-KalmanNet/experiments/comparison_suite}"
export OUT="${OUT:-$PWD/../../../../../output/cvct_scale_pilot_20261214}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=$PWD/../../../.venv/bin/python

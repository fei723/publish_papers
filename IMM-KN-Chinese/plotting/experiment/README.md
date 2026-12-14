Run from IMM-KalmanNet/experiments/comparison_suite at 6d7c216 with its inputs and Python environment.
Set E to the absolute path of this directory. Set OUT to the parent of nclt27_gpu and immkn_full_20261211. Use a fresh D under OUT.
The main NCLT job requires CUDA. The lower-floor control runs on CPU with the same training windows and seeds. In the control only the clipping floor changes in model.py. Do not mix these two sets of weights.

~~~bash
export PYTHONPATH=.:$E
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=$OUT/immkn_v3_repeat
mkdir -p "$D"
for b in cvct mujoco; do
  for s in 17 29 41; do python "$E/fit.py" "$D" "$b" "$s"; done
  python "$E/export.py" "$D" "$b"
  python "$E/heads_eval.py" "$D" "$b"
done
python -m candidates.immkn_v3.long_train nclt "$OUT/nclt27_gpu" "$D" --uniform
for s in 17 29 41; do python -m lower.long_train nclt "$OUT/nclt27_gpu" "$D/relaxed" "$s" --uniform; done
python "$E/real.py" "$D"
python "$E/real.py" "$D" report
python "$E/nclt_heads.py" "$D"
~~~

These commands require the original experiment archives. The two figure generators in the parent directory run independently on the packaged exports. The method keys init and lowinit identify scaled analytical initializations. The method keys ours and low refer to the validation-selected trained checkpoints at the original and relaxed floors. Seed 0 in the outage export denotes a deterministic method. The neural test results in the paper use trained checkpoints only.

## Plain EnsKNets
The two planar tasks use the independent no-attention adaptation at commit 77e7746 on experiment/core-comparison-20261211. Use its comparison_suite checkout and the original immkn_full_20261211 training archive. E is this directory and WORK is a fresh output directory. Set PYTHONPATH=. and the thread counts above. Run each job from the archived checkout.

~~~bash
mkdir -p "$WORK"
for bank in cvct mujoco; do
  for seed in 17 29 41; do
    python "$E/replay_ens.py" "$OUT/immkn_full_20261211" "$WORK" "$bank" "$seed"
  done
done
taskset -c 4 python "$E/ens_latency.py" "$WORK"
~~~

Return to the current comparison_suite to run python "$E/ens_export.py" "$WORK" "$E/../../results/repeated". Copy ens_steps.csv from WORK to results/repeated/timing. The CV/CT fusion stage resumes from the frozen expert bank with the archived RNG state. Fitted validation losses are checked against the original positive-step minima. The existing six-state NCLT experiment is excluded. Timings use the same core and precision in an additional session. Plots and tables can be rebuilt from the packaged exports without training archives.

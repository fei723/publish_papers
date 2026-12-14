# CV/CT training-size pilot

Run from this directory with the publish_papers Python environment. The default
OLD path uses the sibling publish_papers_core_full_20261211 checkout (77e7746)
for the frozen CV/CT generator, expert and single-model adapters and classical
filters. IMM-KN uses the current comparison_suite V3 without legacy F3.
Use a fresh OUT directory if changing the experiment. Do not mix runs.

```bash
source env.sh
mkdir -p "$OUT"
"$p" data.py
for m in IMM_calibrated IMM_adaptive IMM_mismatch; do "$p" common_scale.py "$m"; done
bash cpu.sh &
for m in knet split pair; do bash gpu.sh "$m" & done
wait
"$p" status.py
"$p" plot.py
```

- One realization per 2500-frame track. Training prefixes 20, 500, 2000,
  shared validation 200 (first 600 frames), test 1000 (full length).
  Exact input seeds and SHA256 in data.json. Seeds 17, 29, 41 change network
  initialization and minibatches only. Test RMSE is computed per track in
  the horizontal plane from the third observation onward and then averaged.
  Sample SD across the three runs quantifies training variability only.
- Fixed prior controls are evaluated once. Mismatch uses a single fixed
  parameter draw (17). No prior sensitivity sweep. Single models use CV.
- First two measurements initialize the filters. All nets allow step zero
  in validation selection. A nonfinite validation score cannot win.
  IMM-KN runs on CPU in float64 with 256-step windows, 32-step truncated
  gradients, batch 64, evaluation every 200 updates, patience 800, cap 2400.
  GPU stages use float32, batch 64, sampled 64-frame windows, evaluation
  every 250 updates, patience 1500, cap 4000 per stage. Relative improvement
  threshold 0.001 for patience only. The minimum finite score selects weights.
- Independent adaptation of EnsKNets and AttEnsKNets to two experts.
  One frozen expert pair per size/seed. Both heads use the same cached causal
  expert rollouts and auxiliary mode supervision. Fusion windows start from
  the recorded expert states, with reset LSTM memory. Attention follows the
  local reference's paper_positive_nis convention and Joseph propagation.
  Step zero for either fusion is uniform weighting of fitted experts.
- This pilot compares full recipes at matched trajectory counts, not equal
  compute or identical supervision. Inspect selected steps and learning curves
  before interpreting results. No full-scale publication claim.
- status.py lists completed test scores, active stages and steps. Test vectors
  in each test.json retain common trajectory order. plot.py requires all
  48 results. The background report.sh invokes it on completion.

"""Aggregate highD neural-baseline evaluations (same CI convention as prior highD summaries).

Headline RMSE = mean of per-trajectory RMSE; bootstrap rng(17) x 10000 resamples
of the mean, percentile [2.5, 97.5]. Lane-change strata from frozen test_meta.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = [17, 29, 41]


def per_traj(path):
    ev = json.loads(Path(path).read_text())
    rows = ev['rows']
    failures = sum(r['failure'] is not None for r in rows)
    ok = [r for r in rows if r['failure'] is None]
    rmse = np.array([r['metrics']['rmse_position_m'] for r in ok])
    idx = np.array([r['trajectory_index'] for r in ok])
    return rmse, failures, idx


def stats(rmse):
    rng = np.random.default_rng(17)
    boots = [rmse[rng.integers(0, len(rmse), len(rmse))].mean() for _ in range(10000)]
    return float(rmse.mean()), *np.percentile(boots, [2.5, 97.5])


def main():
    meta = json.loads((ROOT / 'inputs/highd_v1/processed/test_meta.json').read_text())
    lc = np.array([m['numLaneChanges'] for m in meta])
    order = {m['id']: i for i, m in enumerate(meta)}
    cls = json.loads((ROOT / 'runs/selected/classical/highd/evaluation.json').read_text())['runs']
    classical = np.full(len(meta), np.nan)
    for r in cls:
        if r['method'] == 'IMM_calibrated' and not r['failed']:
            classical[order[r['trajectory']]] = r['rmse_position_m']
    print(f'classical IMM: RMSE={np.nanmean(classical):.5f}')
    for name, tmpl in [('Joint-QR', 'runs/neural_baselines/joint_qr/highd_seed{s}/eval/evaluation.json'),
                       ('KalmanNet', 'runs/neural_baselines/kalmannet/highd_seed{s}/eval/evaluation.json')]:
        print(f'\n== {name} ==')
        means = []
        for s in SEEDS:
            path = ROOT / tmpl.format(s=s)
            if not path.exists():
                print(f'seed {s}: MISSING {path}')
                continue
            rmse, failures, idx = per_traj(path)
            m, lo, hi = stats(rmse)
            means.append(m)
            strata = lc[idx]
            zero = rmse[strata == 0].mean()
            lane = rmse[strata >= 1].mean()
            wins = int((rmse < classical[idx]).sum())
            ck = json.loads((path.parent.parent / 'training.json').read_text())
            sel_step = ck.get('best_step', ck.get('selected_step'))
            sel_val = ck.get('best_validation_rmse_m')
            if sel_val is None:
                sel_val = min(e['validation_rmse_m'] for e in ck['history']
                              if e.get('validation_rmse_m') is not None)
            print(f'seed {s}: RMSE={m:.5f} CI=[{lo:.5f},{hi:.5f}] failures={failures} '
                  f'zeroLC={zero:.3f} LC>=1={lane:.3f} wins_vs_classical={wins}/{len(rmse)} '
                  f'selected_step={sel_step} val={sel_val:.4f}')
        if means:
            print(f'{name} mean over seeds: {np.mean(means):.5f}')
    v2 = []
    for s in SEEDS:
        r, _, _ = per_traj(ROOT / f'runs/immkn_persist_v1/highd/seed_{s}/ext100/eval_ft_all_3000/evaluation.json')
        v2.append(r.mean())
    print(f'\n(reference) v2-3000 per-seed: {[round(v, 5) for v in v2]} mean={np.mean(v2):.5f}')


if __name__ == '__main__':
    main()
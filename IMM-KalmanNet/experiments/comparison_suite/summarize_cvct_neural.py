"""Aggregate cvct/rml/mujoco neural head-to-head (CI convention: per-trajectory mean, rng17 x 10000).

MuJoCo replicates (3 noise trials) are averaged within trajectory before
statistics, mirroring the frozen aggregation convention.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import BASE, load

ROOT = Path(__file__).resolve().parent
SEEDS = [17, 29, 41]


def per_traj(path):
    ev = json.loads(Path(path).read_text())
    rows = ev['rows']
    failures = sum(r['failure'] is not None for r in rows)
    by_idx = {}
    for r in rows:
        if r['failure'] is None:
            by_idx.setdefault(r['trajectory_index'], []).append(r['metrics']['rmse_position_m'])
    idx = np.array(sorted(by_idx))
    rmse = np.array([np.mean(by_idx[i]) for i in idx])
    return rmse, failures, idx


def stats(rmse):
    rng = np.random.default_rng(17)
    boots = [rmse[rng.integers(0, len(rmse), len(rmse))].mean() for _ in range(10000)]
    return float(rmse.mean()), *np.percentile(boots, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='cvct', choices=['cvct', 'rml', 'mujoco'])
    a = p.parse_args()
    ds = a.dataset
    _, _, _, test, _ = load(ds, BASE)
    order = {r['id']: i for i, r in enumerate(test)}
    cls = json.loads((ROOT / f'runs/selected/classical/{ds}/evaluation.json').read_text())['runs']
    acc = {}
    for r in cls:
        if r['method'] == 'IMM_calibrated' and not r['failed']:
            acc.setdefault(order[r['trajectory']], []).append(r['rmse_position_m'])
    classical = np.array([np.mean(acc[i]) for i in sorted(acc)])
    print(f'classical IMM: RMSE={classical.mean():.5f}')
    for name, tmpl in [
            ('Joint-QR', 'runs/neural_baselines/joint_qr/{ds}_seed{s}/eval/evaluation.json'),
            ('KalmanNet', 'runs/neural_baselines/kalmannet/{ds}_seed{s}/eval/evaluation.json'),
            ('v2-ftall3000', 'runs/immkn_persist_v1/{ds}/seed_{s}/eval_ft_all_3000/evaluation.json')]:
        print(f'\n== {name} ==')
        means = []
        for s in SEEDS:
            path = ROOT / tmpl.format(ds=ds, s=s)
            if not path.exists():
                print(f'seed {s}: MISSING {path}')
                continue
            rmse, failures, idx = per_traj(path)
            m, lo, hi = stats(rmse)
            means.append(m)
            wins = int((rmse < classical[idx]).sum())
            tj = path.parent.parent / 'training.json'
            extra = ''
            if tj.exists():
                ck = json.loads(tj.read_text())
                sel_step = ck.get('best_step', ck.get('selected_step'))
                extra = f' selected_step={sel_step}'
            else:
                fl = path.parent.parent / 'finetune_log.json'
                if fl.exists():
                    entries = json.loads(fl.read_text())
                    best = min(entries, key=lambda e: e['validation_rmse_m'])
                    extra = f' selected_step={best["step"]} val={best["validation_rmse_m"]:.4f}'
            print(f'seed {s}: RMSE={m:.5f} CI=[{lo:.5f},{hi:.5f}] failures={failures} '
                  f'wins_vs_classical={wins}/{len(rmse)}{extra}')
        if means:
            print(f'{name} mean over seeds: {np.mean(means):.5f}')


if __name__ == '__main__':
    main()
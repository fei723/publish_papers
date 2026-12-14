"""Generate vector figures for the Chinese v2 paper from frozen evaluation artifacts.

English labels (mirrors the Information Fusion reference style). Run from
comparison_suite/ with ../.venv/bin/python. Outputs PDF into manuscript_zh_v2/figures/.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '../../manuscript_zh_v2/figures'
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [17, 29, 41]
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})
C = {'v2': '#d62728', 'Joint-QR': '#ff7f0e', 'KalmanNet': '#1f77b4', 'IMM': '#7f7f7f'}


def per_traj(path):
    ev = json.loads(Path(path).read_text())
    by = {}
    for r in ev['rows']:
        if r['failure'] is None:
            by.setdefault(r['trajectory_index'], []).append(r['metrics']['rmse_position_m'])
    idx = np.array(sorted(by))
    return np.array([np.mean(by[i]) for i in idx]), idx


def cov_agg(path):
    rows = json.loads(Path(path).read_text())['rows']
    ok = [r for r in rows if not r['failed']]
    return (float(np.mean([r['coverage95'] for r in ok])),
            float(np.mean([r['nees_mean'] for r in ok])))


def neural(ds, method, s):
    if method == 'v2':
        if ds == 'highd':
            return ROOT / f'runs/immkn_persist_v1/highd/seed_{s}/ext100/eval_ft_all_3000/evaluation.json'
        return ROOT / f'runs/immkn_persist_v1/{ds}/seed_{s}/eval_ft_all_3000/evaluation.json'
    sub = 'joint_qr' if method == 'Joint-QR' else 'kalmannet'
    return ROOT / f'runs/neural_baselines/{sub}/{ds}_seed{s}/eval/evaluation.json'


def ftlog(ds, s):
    if ds == 'highd':
        return ROOT / f'runs/immkn_persist_v1/highd/seed_{s}/ext100/ft_all_3000/finetune_log.json'
    return ROOT / f'runs/immkn_persist_v1/{ds}/seed_{s}/ft_all_3000/finetune_log.json'


def classical(ds):
    runs = json.loads((ROOT / f'runs/selected/classical/{ds}/evaluation.json').read_text())['runs']
    return np.array([r['rmse_position_m'] for r in runs
                     if r['method'] == 'IMM_calibrated' and not r['failed']])


# ---- mean +/- std across seeds (headline table + fig) ----
means = {}
for ds in ['cvct', 'highd', 'rml', 'mujoco']:
    means[ds] = {}
    for m in ['v2', 'Joint-QR', 'KalmanNet']:
        vals = [per_traj(neural(ds, m, s))[0].mean() for s in SEEDS]
        means[ds][m] = (float(np.mean(vals)), float(np.std(vals)))
    means[ds]['IMM'] = (float(classical(ds).mean()), 0.0)
print('== mean +/- std across seeds ==')
for ds, d in means.items():
    print(ds, {m: (round(a, 5), round(b, 5)) for m, (a, b) in d.items()})

# ---- Fig: cross-dataset RMSE mean +/- std (4 panels) ----
fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
titles = {'cvct': 'CV/CT (switching)', 'highd': 'highD (near-CV)',
          'rml': 'RML-7 (near-identical)', 'mujoco': 'MuJoCo (smooth)'}
for ax, ds in zip(axes, ['cvct', 'highd', 'rml', 'mujoco']):
    ms = ['IMM', 'KalmanNet', 'Joint-QR', 'v2']
    x = np.arange(len(ms))
    mu = [means[ds][m][0] for m in ms]
    sd = [means[ds][m][1] for m in ms]
    ax.bar(x, mu, yerr=sd, capsize=3, color=[C[m] for m in ms], alpha=.85, width=.62)
    best = int(np.argmin(mu))
    ax.patches[best].set_edgecolor('black')
    ax.patches[best].set_linewidth(1.4)
    ax.set_xticks(x)
    ax.set_xticklabels(['IMM', 'KNet', 'JQR', 'v2'], fontsize=8)
    ax.set_title(titles[ds], fontsize=9)
    ax.set_ylabel('position RMSE [m]' if ds == 'cvct' else '')
    ax.grid(axis='y', alpha=.3)
fig.suptitle('Mean $\\pm$ std over 3 seeds (4200-step fair budget); black edge = best', fontsize=9, y=1.02)
fig.savefig(OUT / 'fig_rmse_datasets.pdf')
plt.close(fig)

# ---- Fig: CV/CT per-trajectory RMSE distribution (mimics ref Fig.5) ----
fig, ax = plt.subplots(figsize=(5.2, 3.0))
series = {}
for m in ['v2', 'Joint-QR', 'KalmanNet']:
    acc = {}
    for s in SEEDS:
        rm, idx = per_traj(neural('cvct', m, s))
        for i, v in zip(idx, rm):
            acc.setdefault(i, []).append(v)
    series[m] = np.array([np.mean(acc[i]) for i in sorted(acc)])
series['IMM'] = classical('cvct')
xs = np.linspace(4, 20, 400)
for m in ['IMM', 'KalmanNet', 'Joint-QR', 'v2']:
    kde = gaussian_kde(series[m])
    ax.plot(xs, kde(xs), color=C[m], label=m, lw=1.6)
    ax.fill_between(xs, kde(xs), alpha=.12, color=C[m])
ax.set_xlabel('per-trajectory position RMSE [m]')
ax.set_ylabel('density')
ax.set_title('CV/CT test set (50 trajectories, seed-averaged)')
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=.3)
fig.savefig(OUT / 'fig_rmse_dist_cvct.pdf')
plt.close(fig)

# ---- Fig: validation RMSE vs finetune step (cvct + highd, 3 seeds) ----
fig, axes = plt.subplots(1, 2, figsize=(9, 2.9))
for ax, ds, ttl in zip(axes, ['cvct', 'highd'], ['CV/CT', 'highD']):
    for s, ls in zip(SEEDS, ['-', '--', ':']):
        fl = json.loads(ftlog(ds, s).read_text())
        st = [e['step'] for e in fl]
        vv = [e['validation_rmse_m'] for e in fl]
        ax.plot(st, vv, ls, color=C['v2'], lw=1.3, label=f'seed {s}')
        b = int(np.argmin(vv))
        ax.plot(st[b], vv[b], 'o', color=C['v2'], ms=4)
    ax.set_xlabel('finetune step')
    ax.set_ylabel('validation RMSE [m]')
    ax.set_title(f'{ttl}: all-free finetune (dot = selected)')
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.3)
fig.savefig(OUT / 'fig_val_curve.pdf')
plt.close(fig)

# ---- Fig: calibration coverage95 & NEES (cvct + highd), 2x2 panels ----
fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.6))
covpaths = {
    'cvct': {'v2': 'runs/immkn_persist_v1/cvct/seed_{s}/eval_cov_ft_all_3000/evaluation.json',
             'Joint-QR': 'runs/neural_baselines/joint_qr/cvct_seed{s}/eval_cov/evaluation.json'},
    'highd': {'v2': 'runs/immkn_persist_v1/highd/seed_{s}/ext100/eval_cov_3000/evaluation.json',
              'Joint-QR': 'runs/neural_baselines/joint_qr/highd_seed{s}/eval_cov/evaluation.json'},
}
ms = ['v2', 'Joint-QR', 'IMM']
for col, (ds, ttl) in enumerate([('cvct', 'CV/CT (matched noise)'), ('highd', 'highD (real mismatch)')]):
    cov, nees = [], []
    for m in ms:
        if m == 'IMM':
            rows = json.loads((ROOT / f'runs/selected/classical/{ds}/evaluation.json').read_text())['runs']
            ok = [r for r in rows if r['method'] == 'IMM_calibrated' and not r['failed']]
            cov.append(np.mean([r['coverage95'] for r in ok]))
            nees.append(np.nan)
        else:
            cs = [cov_agg(ROOT / covpaths[ds][m].format(s=s)) for s in SEEDS]
            cov.append(np.mean([c for c, _ in cs]))
            nees.append(np.mean([n for _, n in cs]))
    x = np.arange(len(ms))
    ax = axes[0, col]
    ax.bar(x, cov, .6, color=[C[m] for m in ms], alpha=.85)
    ax.axhline(.95, color='k', ls='--', lw=.8)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(ms, fontsize=8)
    ax.set_ylabel('coverage95')
    ax.set_title(ttl, fontsize=9)
    ax.grid(axis='y', alpha=.3)
    ax = axes[1, col]
    ax.bar(x, nees, .6, color=[C[m] for m in ms], alpha=.55, hatch='//')
    ax.axhline(2.0, color='k', ls=':', lw=.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ms, fontsize=8)
    ax.set_ylabel('NEES mean')
    ax.grid(axis='y', alpha=.3)
axes[0, 0].text(0.02, 0.97, 'ideal 0.95', transform=axes[0, 0].transAxes, fontsize=7, va='top')
axes[1, 0].text(0.02, 0.97, 'ideal 2', transform=axes[1, 0].transAxes, fontsize=7, va='top')
fig.suptitle('Covariance calibration (frozen score() semantics), mean over 3 seeds', fontsize=9)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / 'fig_calibration.pdf')
plt.close(fig)

print('figures written to', OUT)
for p in sorted(OUT.glob('*.pdf')):
    print(' ', p.name)
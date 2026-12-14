"""Candidate covariance evaluation on highD: frozen score() NEES/coverage semantics.

Mirrors reference_code/revision/run_final.py score(): position-block NEES from
fused covariance, skip first 2 frames, coverage95 = mean(NEES <= 5.991464547).
Same test observations/seeds as run_candidate.py. Non-frozen entry.
"""
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import BASE, load, observation, trajectory_metrics
from highd_data import load_highd, observation_highd
from candidates.immkn_persist_v1.model import load_bundle, rollout

CHI2_95_DF2 = 5.991464547


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--dataset', default='highd', choices=['highd', 'cvct', 'rml', 'mujoco'])
    p.add_argument('--factory', help='module:entry returning predict_cov(y)->(est,cov); default v2 bundle path')
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.dataset == 'highd':
        spec, _, _, test, _ = load_highd(BASE)
        obs_fn = observation_highd
    else:
        spec, _, _, test, _ = load(a.dataset, BASE)
        obs_fn = observation
    predict_cov = None
    bundle = None
    ctx = False
    if a.factory:
        module, entry = a.factory.split(':')
        predict_cov = getattr(importlib.import_module(module), entry)(a.checkpoint, spec, 'cpu')
    else:
        bundle = load_bundle(a.checkpoint)
        ctx = bundle.protocol.get('include_covariance_context', False)
    pos = list(spec.position)
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    started = time.time()
    for i, r in enumerate(test):
        y = obs_fn(r, spec, 81000 + 100 * i)
        row = dict(trajectory=r['id'], trajectory_index=i, failed=False)
        try:
            if predict_cov is not None:
                est, cov = predict_cov(y.copy())
            else:
                with torch.inference_mode():
                    out = rollout(y, spec, bundle, learn_mix=True, learn_cov=True,
                                  dtype=torch.float64, net_dtype=torch.float32,
                                  include_covariance_context=ctx)
                est = out['x'][0].numpy()
                cov = out['fused_cov'][0].numpy()
            row.update(trajectory_metrics(r['x'][:, pos], est[:, pos], 2))
            if row['peak_position_error_m'] > 1000:
                raise FloatingPointError('Diverged beyond 1000 m')
            error = est[2:, pos] - r['x'][2:, pos]
            pc = cov[2:][:, pos][:, :, pos]
            nees = np.einsum('ti,ti->t', error, np.linalg.solve(pc, error[:, :, None])[:, :, 0])
            row['coverage95'] = float(np.mean(nees <= CHI2_95_DF2))
            row['nees_mean'] = float(np.mean(nees))
            row['nees_median'] = float(np.median(nees))
        except (FloatingPointError, np.linalg.LinAlgError, ValueError, RuntimeError) as e:
            row.update(failed=True, error=str(e))
        rows.append(row)
    (a.output / 'evaluation.json').write_text(json.dumps(dict(
        method=a.name, dataset=a.dataset, checkpoint=str(a.checkpoint),
        nees_protocol='frozen run_final.score semantics: position-block fused cov, skip 2, chi2 df2 95%',
        rows=rows, seconds=time.time() - started), indent=2) + '\n')
    ok = [r for r in rows if not r['failed']]
    print(a.name, 'n=', len(rows), 'failures=', len(rows) - len(ok),
          'RMSE=%.5f' % np.mean([r['rmse_position_m'] for r in ok]),
          'coverage95=%.3f' % np.mean([r['coverage95'] for r in ok]),
          'NEESmean=%.2f' % np.mean([r['nees_mean'] for r in ok]))


if __name__ == '__main__':
    main()
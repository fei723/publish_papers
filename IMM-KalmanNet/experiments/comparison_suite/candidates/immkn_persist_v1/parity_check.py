"""Parity/causality/reset gates for the persistent-hidden IMM-KN v2.

Run from comparison_suite/:
  python -m candidates.immkn_persist_v1.parity_check            # analytical only
  python -m candidates.immkn_persist_v1.parity_check BUNDLE [DATASET]
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import BASE, load, observation
from highd_data import load_highd, observation_highd
from revision.consistent_imm import filter_imm as legacy_filter
from .model import rollout, load_bundle
from .numpy_reference import filter_imm_v2


def _load(kind):
    return load_highd(BASE) if kind == 'highd' else load(kind, BASE)


def _obs(rec, spec, seed):
    return observation_highd(rec, spec, seed) if spec.name == 'highd' else observation(rec, spec, seed)


def analytical_parity(kind):
    spec, _, _, test, _ = _load(kind)
    rec = max(test, key=lambda r: len(r['x']))
    y = _obs(rec, spec, 81000)
    x_np, u_np, cov_np, _ = legacy_filter(y, spec)
    out = rollout(y, spec, dtype=torch.float64)
    dx = np.abs(out['x'][0].numpy() - x_np).max()
    du = np.abs(out['u'][0].numpy() - u_np).max()
    dc = np.abs(out['fused_cov'][0].numpy() - cov_np).max()
    print(f'{kind} analytical parity: max|dx|={dx:.3e} max|du|={du:.3e} max|dcov|={dc:.3e}')
    assert dx < 1e-8 and du < 1e-10 and dc < 1e-8, f'{kind} analytical parity failed'


def causality_and_reset(kind):
    spec, _, _, test, _ = _load(kind)
    y = _obs(test[0], spec, 81000)
    a = rollout(y, spec, dtype=torch.float64)['x'][0].numpy()
    b = rollout(y, spec, dtype=torch.float64)['x'][0].numpy()
    assert np.array_equal(a, b), 'reset/repeat determinism failed'
    other = _obs(test[1], spec, 81100)
    rollout(other, spec, dtype=torch.float64)
    c = rollout(y, spec, dtype=torch.float64)['x'][0].numpy()
    assert np.array_equal(a, c), 'state leakage across calls'
    changed = y.copy()
    cut = min(100, len(y) // 2)
    changed[cut:] += 10.0
    d = rollout(changed, spec, dtype=torch.float64)['x'][0].numpy()
    assert np.array_equal(a[:cut], d[:cut]), 'future dependence detected'
    print(f'{kind} causality, per-call reset, no leakage: OK')


def learned_parity(bundle_path, kind='cvct'):
    spec, _, _, test, _ = _load(kind)
    bundle = load_bundle(bundle_path)
    rec = max(test, key=lambda r: len(r['x']))
    y = _obs(rec, spec, 81000)[:300]
    ctx = bundle.protocol.get('include_covariance_context', False)

    class NumpyPredictor:
        include_covariance_context = ctx

        def __init__(self):
            self.hidden = {}

        def reset(self):
            self.hidden = {}

        def __call__(self, key, vec):
            e = bundle.entries[key]
            v = (np.asarray(vec, dtype=np.float32) - e['mean'].numpy()) / e['std'].numpy()
            with torch.inference_mode():
                if key == 'mu':
                    out = e['net'](torch.as_tensor(v[None, None, :], dtype=torch.float32))
                else:
                    h = self.hidden.get(key)
                    if h is None:
                        h = torch.zeros(1, e['net'].gru.hidden_size, dtype=torch.float32)
                    out, h = e['net'](torch.as_tensor(v[None], dtype=torch.float32), h)
                    self.hidden[key] = h
            return out.numpy().ravel().astype(float) * float(e['scale'])

    x_np, u_np, _ = filter_imm_v2(y, spec, predictor=NumpyPredictor(),
                                  learn_mix=True, learn_cov=True, include_covariance_context=ctx)
    with torch.inference_mode():
        out = rollout(y, spec, bundle, learn_mix=True, learn_cov=True,
                      dtype=torch.float64, net_dtype=torch.float32, include_covariance_context=ctx)
    dx = np.abs(out['x'][0].numpy() - x_np).max()
    du = np.abs(out['u'][0].numpy() - u_np).max()
    print(f'{kind} learned parity: max|dx|={dx:.3e} max|du|={du:.3e}')
    assert dx < 1e-6 and du < 1e-8, 'learned parity failed'
    with torch.inference_mode():
        a = rollout(y, spec, bundle, learn_mix=True, learn_cov=True,
                    include_covariance_context=ctx)['x'][0].numpy()
        rollout(_obs(test[1], spec, 81100)[:300], spec, bundle,
                learn_mix=True, learn_cov=True, include_covariance_context=ctx)
        b = rollout(y, spec, bundle, learn_mix=True, learn_cov=True,
                    include_covariance_context=ctx)['x'][0].numpy()
        assert np.array_equal(a, b), 'learned hidden leakage across calls'
        cut = min(150, len(y) // 2)
        changed = y.copy()
        changed[cut:] += 10.0
        c = rollout(changed, spec, bundle, learn_mix=True, learn_cov=True,
                    include_covariance_context=ctx)['x'][0].numpy()
    assert np.array_equal(a[:cut], c[:cut]), 'learned future dependence'
    print(f'{kind} learned causality/reset/no-leakage: OK')


if __name__ == '__main__':
    torch.set_num_threads(1)
    for kind in ('cvct', 'rml', 'mujoco', 'highd'):
        analytical_parity(kind)
        causality_and_reset(kind)
    if len(sys.argv) > 1:
        learned_parity(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'cvct')
    print('PARITY PASS')
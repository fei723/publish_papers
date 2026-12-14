"""Numpy<->torch parity, causality and reset checks for the differentiable IMM.

Gate required by EXPERIMENT_PLAN 12.2 before any fine-tuning. Run from
comparison_suite/: python -m candidates.immkn_distill_ft_v1.parity_check
"""
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import BASE, load, observation
from revision.consistent_imm import filter_imm as numpy_filter
from .model import rollout, load_bundle


def analytical_parity():
    spec, train, _, test, _ = load('cvct', BASE)
    rec = test[0]
    y = observation(rec, spec, 81000)
    x_np, u_np, cov_np, _ = numpy_filter(y, spec)
    out = rollout(y, spec, dtype=torch.float64)
    dx = np.abs(out['x'][0].numpy() - x_np).max()
    du = np.abs(out['u'][0].numpy() - u_np).max()
    dc = np.abs(out['fused_cov'][0].numpy() - cov_np).max()
    print(f'analytical parity: max|dx|={dx:.3e} max|du|={du:.3e} max|dcov|={dc:.3e}')
    assert dx < 1e-8 and du < 1e-10 and dc < 1e-8, 'analytical parity failed'


def causality_and_reset():
    spec, _, _, test, _ = load('cvct', BASE)
    y = observation(test[0], spec, 81000)
    a = rollout(y, spec, dtype=torch.float64)['x'][0].numpy()
    b = rollout(y, spec, dtype=torch.float64)['x'][0].numpy()
    assert np.array_equal(a, b), 'reset/repeat determinism failed'
    changed = y.copy()
    changed[100:] += 10.0
    c = rollout(changed, spec, dtype=torch.float64)['x'][0].numpy()
    assert np.array_equal(a[:100], c[:100]), 'future dependence detected'
    print('causality and per-call reset: OK')


def learned_parity(bundle_path, kind='cvct'):
    """Torch learned rollout vs numpy filter driven by the same bundle."""
    spec, _, _, test, _ = load(kind, BASE)
    bundle = load_bundle(bundle_path)
    y = observation(test[0], spec, 81000)[:300]

    class NumpyPredictor:
        include_covariance_context = bundle.protocol.get('include_covariance_context', False)

        def __init__(self):
            self.buffers = {}

        def reset(self):
            self.buffers = {}

        def __call__(self, key, vec):
            e = bundle.entries[key]
            buf = self.buffers.setdefault(key, [])
            buf.append(np.asarray(vec, dtype=np.float32))
            if len(buf) > e['window']:
                buf.pop(0)
            rows = [buf[0]] * (e['window'] - len(buf)) + buf
            v = (np.stack(rows)[None] - e['mean'].numpy()) / e['std'].numpy()
            with torch.inference_mode():
                out = e['net'](torch.as_tensor(v, dtype=torch.float32))
            return out.numpy().ravel().astype(float) * float(e['scale'])

    x_np, u_np, _, _ = numpy_filter(y, spec, predictor=NumpyPredictor(), learn_mix=True, learn_cov=True)
    with torch.inference_mode():
        out = rollout(y, spec, bundle, learn_mix=True, learn_cov=True,
                      dtype=torch.float64, net_dtype=torch.float32,
                      include_covariance_context=bundle.protocol.get('include_covariance_context', False))
    dx = np.abs(out['x'][0].numpy() - x_np).max()
    du = np.abs(out['u'][0].numpy() - u_np).max()
    print(f'learned parity: max|dx|={dx:.3e} max|du|={du:.3e}')
    assert dx < 1e-6 and du < 1e-8, 'learned parity failed'
    with torch.inference_mode():
        ctx = bundle.protocol.get('include_covariance_context', False)
        a = rollout(y, spec, bundle, learn_mix=True, learn_cov=True,
                    include_covariance_context=ctx)['x'][0].numpy()
        cut = min(150, len(y) // 2)
        changed = y.copy()
        changed[cut:] += 10.0
        c = rollout(changed, spec, bundle, learn_mix=True, learn_cov=True,
                    include_covariance_context=ctx)['x'][0].numpy()
    assert np.array_equal(a[:cut], c[:cut]), 'learned future dependence'
    print('learned causality: OK')


if __name__ == '__main__':
    torch.set_num_threads(1)
    analytical_parity()
    causality_and_reset()
    if len(sys.argv) > 1:
        learned_parity(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'cvct')
    print('PARITY PASS')
"""highD/cvct KalmanNet training: non-frozen mirror of run.py knet pilot protocol.

Frozen adapters/official.py KalmanNet wrapper imported unmodified; differences
declared BEFORE training (protocol_neural.json / protocol_cvct_neural.json):
CPU device, matched 4200-step budget, single-model A/Q grid on validation
(mirrors run.py selected()). highd uses train_ext 100 + factor U(0.5,1.5);
cvct uses frozen data + native log-uniform(.16,4) augmentation.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import BASE, load, observation, trajectory_metrics
from adapters.official import KalmanNet
from revision.consistent_imm import Spec, filter_imm, spd
from highd_data import load_highd, observation_highd, PROCESSED


def normalized(y, x, H, pos):
    offset = np.zeros((len(y), 1, H.shape[1]))
    offset[:, :, list(pos)] = (y[:, :1] @ np.linalg.pinv(H).T)[:, :, list(pos)]
    return y - offset @ H.T, None if x is None else x - offset, offset


def select_model(spec, tr, val, output, obs_fn, dataset):
    path = output / 'model_selection.json'
    if path.exists():
        return json.loads(path.read_text())
    scores = []
    for i, A in enumerate(spec.a):
        cov = []
        for rec in tr:
            e = rec['x'][1:] - rec['x'][:-1] @ A.T
            cov.append(np.cov(e.T))
        Q = spd(np.median(cov, axis=0))
        for scale in [.1, 1., 10.]:
            ss = Spec(np.array([A]), spec.h, np.ones((1, 1)), spd(Q * scale), spec.r, spec.position, spec.name)
            values = []
            for j, rec in enumerate(val):
                short = dict(rec, x=rec['x'][:600])
                y = obs_fn(short, spec, 71000 + j)
                est = filter_imm(y, ss)[0]
                values.append(trajectory_metrics(short['x'][:, spec.position], est[:, spec.position], 2)['rmse_position_m'])
            scores.append(dict(index=i, q_scale=scale, q=ss.q.tolist(),
                               validation_rmse_m=float(np.mean(values))))
    best = min(scores, key=lambda s: s['validation_rmse_m'])
    result = dict(dataset=dataset, A=spec.a[best['index']].tolist(), H=spec.h.tolist(),
                  Q=best['q'], selected=best, grid=scores,
                  selection='validation only, seed 71000+j, first 600 frames')
    path.write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='highd', choices=['highd', 'cvct', 'rml', 'mujoco'])
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--steps', type=int, default=4200)
    p.add_argument('--learning-rate', type=float, default=.001)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.dataset == 'highd':
        protocol = json.loads((PROCESSED / 'protocol_neural.json').read_text())
        spec, tr, val, _, _ = load_highd(extended=True)
        obs_fn = observation_highd
    else:
        proto_name = 'protocol_cvct_neural.json' if a.dataset == 'cvct' else 'protocol_rml_mujoco_neural.json'
        protocol = json.loads((ROOT / 'reports/immkn_v2_20261213' / proto_name).read_text())
        spec, tr, val, _, _ = load(a.dataset, BASE)
        obs_fn = observation
    sel = select_model(spec, tr, val, a.output, obs_fn, a.dataset)
    A = np.array(sel['A'])
    H = spec.h
    pos = list(spec.position)
    net = KalmanNet(A, H, 'cpu')
    opt = torch.optim.Adam(net.parameters(), lr=a.learning_rate, weight_decay=.0001)
    history = []
    started = time.time()
    best = float('inf')
    beststep = None
    std = np.sqrt(np.diag(spec.r))
    denom = float(np.diag(spec.r)[np.argmax(abs(H[:, pos]), axis=0)].sum())

    def validate():
        net.eval()
        values = []
        with torch.no_grad():
            for i, r in enumerate(val):
                short = dict(r, x=r['x'][:600])
                y = obs_fn(short, spec, 31000 + i)
                yn, _, off = normalized(y[None], None, H, pos)
                est = net.rollout(torch.tensor(yn, dtype=torch.float32)).cpu().numpy()[0] + off[0]
                v = trajectory_metrics(short['x'][:, pos], est[:, pos], 2)['rmse_position_m'] if np.isfinite(est).all() else float('inf')
                values.append(v)
        return float(np.mean(values))

    def checkpoint(step, loss=None):
        nonlocal best, beststep
        try:
            v = validate()
        except (ValueError, FloatingPointError):
            v = float('inf')
        entry = dict(step=step, loss=loss, validation_rmse_m=v if np.isfinite(v) else None, seconds=time.time() - started)
        history.append(entry)
        print(a.dataset, 'knet', a.seed, entry, flush=True)
        if np.isfinite(v) and v < best:
            best = v
            beststep = step
            torch.save(dict(state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                            method='knet', dataset=a.dataset, seed=a.seed, A=A.tolist(), H=H.tolist(), Q=sel['Q'],
                            selected_step=step, validation_rmse_m=best,
                            translation_centering='first noisy observation position only'),
                       a.output / 'weights.pt')
        (a.output / 'training.json').write_text(json.dumps(dict(
            dataset=a.dataset, method='knet', seed=a.seed, updates=a.steps, learning_rate=a.learning_rate,
            best_step=beststep, history=history, model_selection=sel, protocol=protocol,
            normalization='subtract first observed position; losses divided by nominal position variance sum',
            seconds=time.time() - started), indent=2) + '\n')

    checkpoint(0)
    for step in range(a.steps):
        x = []
        for i in rng.integers(0, len(tr), 16):
            xx = tr[i]['x']
            begin = int(rng.integers(0, len(xx) - 64 + 1))
            x.append(xx[begin:begin + 64])
        x = np.stack(x)
        if a.dataset == 'highd':
            ff = rng.uniform(0.5, 1.5, (16, 2))
        else:
            ff = np.exp(rng.uniform(np.log(.16), np.log(4), (16, 2)))
        factor = np.repeat(ff[:, 0, None], 64, axis=1)
        change = rng.random(16) < .5
        factor[change, 32:] = ff[change, 1, None]
        y = x @ H.T + rng.normal(size=(16, 64, H.shape[0])) * std[None, None, :] * np.sqrt(factor)[:, :, None]
        yn, xn, _ = normalized(y, x, H, pos)
        net.train()
        est = net.rollout(torch.tensor(yn, dtype=torch.float32))
        target = torch.tensor(xn[:, :, pos], dtype=torch.float32)
        err = est[:, 8:][:, :, pos]
        loss = (err - target[:, 8:]).square().sum(-1).mean() / denom
        if not torch.isfinite(loss):
            (a.output / 'FAILURE.json').write_text(json.dumps(dict(step=step + 1, reason='nonfinite loss; unchanged official gain retained')) + '\n')
            print(a.dataset, 'knet', a.seed, 'FAILURE nonfinite loss at step', step + 1, flush=True)
            return
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
        if not torch.isfinite(norm):
            (a.output / 'FAILURE.json').write_text(json.dumps(dict(step=step + 1, reason='nonfinite gradient; unchanged official equations retained')) + '\n')
            print(a.dataset, 'knet', a.seed, 'FAILURE nonfinite gradient at step', step + 1, flush=True)
            return
        opt.step()
        if (step + 1) % 100 == 0 or step + 1 == a.steps:
            checkpoint(step + 1, float(loss.detach()))
    (a.output / 'COMPLETE').write_text('Training complete. Validation-only checkpoint.\n')


if __name__ == '__main__':
    main()
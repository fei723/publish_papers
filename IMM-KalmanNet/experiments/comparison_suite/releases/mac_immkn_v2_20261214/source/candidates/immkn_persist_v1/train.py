"""Staged training for persistent-hidden IMM-KN v2 (EXPERIMENT_PLAN 12 route).

Stage 1 distill: sequence truncated BPTT (persistent hidden cannot be trained
on shuffled windows). Teacher = v2 analytical rollout, parity-checked against
the frozen numpy reference; per-trajectory Q from training-truth residuals.
Stage 2 finetune: identical tiered protocol to immkn_distill_ft_v1 (Q/mu free,
P/S frozen), validation selection includes the no-finetune candidate.

Exploratory single-seed development entry. Run from comparison_suite/:
  python -m candidates.immkn_persist_v1.train distill --dataset cvct --output runs/immkn_persist_v1/cvct/seed_17
  python -m candidates.immkn_persist_v1.train finetune --dataset cvct --bundle runs/.../distill.pt --output runs/.../ft
"""
import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import BASE, load, observation, trajectory_metrics
from highd_data import load_highd, observation_highd
from revision.run_benchmark import reference_residuals
from revision.consistent_imm import spd as np_spd
from candidates.immkn_distill_ft_v1.model import save_bundle
from .model import feature_sizes, make_net, rollout, load_bundle


def load_dataset(name, extended=False):
    return load_highd(BASE, extended=extended) if name == 'highd' else load(name, BASE)


def obs(rec, spec, seed):
    return observation_highd(rec, spec, seed) if spec.name == 'highd' else observation(rec, spec, seed)


def teacher_records(data, spec, seed):
    out = []
    for i, r in enumerate(data):
        res, _ = reference_residuals(r, spec)
        q = np_spd(np.cov(res.T))
        rng = np.random.default_rng(seed + i)
        factor = rng.uniform(0, 2) if spec.name == 'rml' else rng.uniform(100 / 150, 200 / 150) if spec.name == 'cvct' else rng.uniform(0.5, 1.5) if spec.name == 'highd' else 1.0
        y = r['x'] @ spec.h.T + rng.multivariate_normal(np.zeros(len(spec.r)), spec.r * factor, size=len(r['x']))
        with torch.inference_mode():
            rec = rollout(y, replace(spec, q=q, r=spec.r * factor), collect=True, dtype=torch.float64)
        out.append(({k: v[0].numpy() for k, v in rec['features'].items()},
                    {k: v[0].reshape(v[0].shape[0], -1).numpy() for k, v in rec['labels'].items()}))
    return out


def distill(a):
    torch.set_num_threads(a.threads)
    spec, train, val, _, source = load_dataset(a.dataset, a.extended)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    started = time.time()
    tr = teacher_records(train, spec, 21000)
    va = teacher_records(val, spec, 31000)
    print(f'teacher records: train={len(tr)} val={len(va)} seconds={time.time()-started:.1f}', flush=True)
    sizes = feature_sizes(spec)
    entries = {}
    losses = {}
    for number, key in enumerate(sizes):
        ins, outs = sizes[key]
        flat = np.concatenate([f[key] for f, _ in tr])
        mean = flat.mean(0)
        std = np.maximum(flat.std(0), 1e-6)
        target = np.concatenate([l[key] for f, l in tr])
        scale = max(float(np.sqrt(np.mean(target ** 2))), 1e-8)
        tx = [torch.as_tensor((f[key] - mean) / std, dtype=torch.float32) for f, _ in tr]
        ty = [torch.as_tensor(l[key] / scale, dtype=torch.float32) for f, l in tr]
        vx = [torch.as_tensor((f[key] - mean) / std, dtype=torch.float32) for f, _ in va]
        vy = [torch.as_tensor(l[key] / scale, dtype=torch.float32) for f, l in va]
        torch.manual_seed(a.seed + number)
        net = make_net(key, ins, outs)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)

        def forward_seq(x):
            if key == 'mu':
                return net(x[:, None, :])
            h = torch.zeros(x.shape[0], net.gru.hidden_size, dtype=torch.float32)
            outs = []
            for t in range(x.shape[1]):
                o, h = net(x[:, t], h)
                outs.append(o)
            return torch.stack(outs, dim=1)

        def val_mse():
            net.eval()
            with torch.no_grad():
                total, count = 0.0, 0
                for x, y in zip(vx, vy):
                    pred = forward_seq(x[None])
                    total += float((pred[0] - y).square().sum())
                    count += y.numel()
            return total / count

        best, best_step, best_state = float('inf'), 0, None
        for step in range(a.steps):
            if step % 100 == 0 or step == a.steps - 1:
                score = val_mse()
                if score < best:
                    best, best_step = score, step
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.train()
            idx = rng.choice(len(tx), min(a.batch, len(tx)), replace=True)
            starts = [int(rng.integers(0, max(1, len(tx[i]) - a.frames + 1))) for i in idx]

            def segment(t, i, s):
                c = t[i][s:s + a.frames]
                if len(c) < a.frames:
                    c = torch.cat([c, c[-1:].expand(a.frames - len(c), -1)], 0)
                return c

            xb = torch.stack([segment(tx, i, s) for i, s in zip(idx, starts)])
            yb = torch.stack([segment(ty, i, s) for i, s in zip(idx, starts)])
            pred = forward_seq(xb)
            loss = (pred[:, a.burn_in:] - yb[:, a.burn_in:]).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
            opt.step()
        net.load_state_dict(best_state)
        net.eval()
        entries[key] = dict(net=net, window=1, input=ins, output=outs,
                            mean=torch.tensor(mean, dtype=torch.float32),
                            std=torch.tensor(std, dtype=torch.float32),
                            scale=torch.tensor(scale, dtype=torch.float32))
        losses[key] = dict(validation_mse=best, best_step=best_step)
        print(f'{key}: val={best:.5g} step={best_step}', flush=True)
    from candidates.immkn_distill_ft_v1.model import Bundle
    bundle = Bundle(entries, dict(learn_mix=True, learn_cov=True, include_covariance_context=True,
                                  persistent_hidden=True, feature_version='v2'))
    a.output.mkdir(parents=True, exist_ok=False)
    save_bundle(a.output / 'distill.pt', bundle, dict(
        stage='distill', dataset=a.dataset, seed=a.seed, steps=a.steps,
        frames=a.frames, burn_in=a.burn_in, batch=a.batch,
        source=source, teacher_seeds=dict(train=21000, validation=31000),
        losses=losses, seconds=time.time() - started,
        protocol='v2 persistent hidden + noise features; sequence TBPTT distillation; analytical teacher parity-checked; no test data used'))
    (a.output / 'distill_log.json').write_text(json.dumps(losses, indent=2) + '\n')
    print('distill done:', a.output, flush=True)


def val_score(bundle, spec, val, frames=600):
    clips = [obs(r, spec, 31000 + i)[:frames] for i, r in enumerate(val)]
    lengths = [len(c) for c in clips]
    width = max(lengths)
    ys = np.stack([np.pad(c, ((0, width - len(c)), (0, 0)), mode='edge') for c in clips])
    with torch.inference_mode():
        out = rollout(ys, spec, bundle, learn_mix=True, learn_cov=True,
                      dtype=torch.float64, net_dtype=torch.float32,
                      include_covariance_context=bundle.protocol.get('include_covariance_context', False))
    est = out['x'].numpy()
    scores = [trajectory_metrics(r['x'][:lengths[i], list(spec.position)], est[i][:lengths[i], list(spec.position)], 2)['rmse_position_m']
              for i, r in enumerate(val)]
    return float(np.mean(scores)), scores


def finetune(a):
    torch.set_num_threads(a.threads)
    spec, train, val, _, source = load_dataset(a.dataset, a.extended)
    bundle = load_bundle(a.bundle)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed + 1000)
    normalizer = float(np.trace(spec.r))
    trainable, frozen = [], []
    for key, e in bundle.entries.items():
        tier = 'free' if a.tiers == 'all' or key in ('Q', 'mu') else 'frozen'
        for p in e['net'].parameters():
            p.requires_grad_(tier == 'free')
        (trainable if tier == 'free' else frozen).append(key)
    params = [p for e in bundle.entries.values() for p in e['net'].parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    a.output.mkdir(parents=True, exist_ok=False)
    base_score, base_rows = val_score(bundle, spec, val)
    history = [dict(step=0, validation_rmse_m=base_score, per_trajectory=base_rows)]
    best, best_step, best_state = base_score, 0, None
    print(f'step 0 (no finetune): val={base_score:.6f}', flush=True)
    ys = [obs(r, spec, 21000 + i) for i, r in enumerate(train)]
    xs = [r['x'] for r in train]
    pos = list(spec.position)
    started = time.time()
    failures = []
    for step in range(1, a.updates + 1):
        if a.lr_decay == 'cosine':
            lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.updates))
            for g in opt.param_groups:
                g['lr'] = lr
        idx = rng.choice(len(train), a.batch, replace=True)
        starts = [int(rng.integers(0, len(xs[i]) - a.frames)) for i in idx]
        yb = torch.tensor(np.stack([ys[i][s:s + a.frames] for i, s in zip(idx, starts)]), dtype=torch.float32)
        xb = torch.tensor(np.stack([xs[i][s:s + a.frames][:, pos] for i, s in zip(idx, starts)]), dtype=torch.float32)
        try:
            out = rollout(yb, spec, bundle, learn_mix=True, learn_cov=True,
                          dtype=torch.float32, net_dtype=torch.float32,
                          include_covariance_context=bundle.protocol.get('include_covariance_context', False),
                          collect=a.anchor > 0)
            err = out['x'][:, a.burn_in:][:, :, pos] - xb[:, a.burn_in:]
            loss = err.square().sum(-1).mean() / normalizer
            if a.anchor > 0:
                with torch.inference_mode():
                    ref = rollout(yb, spec, dtype=torch.float64, collect=True)
                terms = []
                for k in out['labels']:
                    lab = out['labels'][k][:, a.burn_in:].to(torch.float32)
                    tgt = ref['labels'][k][:, a.burn_in:].to(torch.float32)
                    terms.append((lab - tgt).square().mean() / (tgt.square().mean() + 1e-12))
                loss = loss + a.anchor * torch.stack(terms).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        except (FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
            failures.append(dict(step=step, reason=str(exc)))
            print(f'ABORT step {step}: {exc}', flush=True)
            break
        if step % a.eval_every == 0 or step == a.updates:
            score, rows = val_score(bundle, spec, val)
            history.append(dict(step=step, validation_rmse_m=score, per_trajectory=rows,
                                train_loss=float(loss.detach())))
            if score < best:
                best, best_step = score, step
                best_state = {k: {n: p.detach().clone() for n, p in e['net'].state_dict().items()}
                              for k, e in bundle.entries.items()}
            print(f'step {step}: loss={float(loss.detach()):.5f} val={score:.6f} best={best:.6f}@{best_step}', flush=True)
    if best_state is not None:
        for k, e in bundle.entries.items():
            e['net'].load_state_dict(best_state[k])
    save_bundle(a.output / 'finetuned.pt', bundle, dict(
        stage='finetune', dataset=a.dataset, seed=a.seed, base_bundle=str(a.bundle),
        updates=a.updates, frames=a.frames, burn_in=a.burn_in, batch=a.batch, lr=a.lr,
        tiers=dict(free=trainable, frozen=frozen), selected_step=best_step,
        lr_decay=a.lr_decay, anchor_lambda=a.anchor,
        validation_rmse_m=best, no_finetune_validation_rmse_m=base_score,
        failures=failures, seconds=time.time() - started,
        protocol=f'plan 12.3 finetune on v2 persistent-hidden bundle; tiers={a.tiers} (tiered: Q/mu free, P/S frozen; all: every net free); validation selection includes no-finetune'))
    (a.output / 'finetune_log.json').write_text(json.dumps(history, indent=2) + '\n')
    print(f'finetune done: selected step {best_step}, val {best:.6f} (base {base_score:.6f})', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='stage', required=True)
    d = sub.add_parser('distill')
    d.add_argument('--dataset', default='cvct', choices=['cvct', 'rml', 'mujoco', 'highd'])
    d.add_argument('--seed', type=int, default=17)
    d.add_argument('--steps', type=int, default=1200)
    d.add_argument('--frames', type=int, default=128)
    d.add_argument('--burn-in', type=int, default=16)
    d.add_argument('--batch', type=int, default=8)
    d.add_argument('--threads', type=int, default=4)
    d.add_argument('--extended', action='store_true', help='highD Arm A: train_ext 100 tracks')
    d.add_argument('--output', type=Path, required=True)
    f = sub.add_parser('finetune')
    f.add_argument('--dataset', default='cvct', choices=['cvct', 'rml', 'mujoco', 'highd'])
    f.add_argument('--bundle', type=Path, required=True)
    f.add_argument('--seed', type=int, default=17)
    f.add_argument('--updates', type=int, default=200)
    f.add_argument('--frames', type=int, default=64)
    f.add_argument('--burn-in', type=int, default=8)
    f.add_argument('--batch', type=int, default=16)
    f.add_argument('--lr', type=float, default=3e-5)
    f.add_argument('--tiers', default='tiered', choices=['tiered', 'all'])
    f.add_argument('--lr-decay', default='none', choices=['none', 'cosine'])
    f.add_argument('--anchor', type=float, default=0.0, help='teacher-output anchor weight (Arm B: 0.1)')
    f.add_argument('--eval-every', type=int, default=50)
    f.add_argument('--threads', type=int, default=4)
    f.add_argument('--extended', action='store_true', help='highD Arm A: train_ext 100 tracks')
    f.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.stage == 'distill':
        distill(args)
    else:
        finetune(args)
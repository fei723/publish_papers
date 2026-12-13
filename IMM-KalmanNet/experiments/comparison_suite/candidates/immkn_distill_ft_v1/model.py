"""Differentiable torch IMM-KN: original internal-parameter route, staged training.

Reimplements legacy/revision/consistent_imm.py semantics in torch so the filter
recursion supports truncated BPTT fine-tuning. Analytical mode must match the
numpy reference (see parity_check.py). Networks mirror legacy/function.py
architectures with identical parameter names so frozen weights stay loadable.
"""
import numpy as np
import torch
from torch import nn


class GRUModelPQ(nn.Module):
    """Legacy GRUModelP / GRUModelQ architecture."""

    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.gru = nn.GRU(64, 128, 1, batch_first=True)
        self.fc2 = nn.Linear(128, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.fc1(x))
        out, _ = self.gru(out)
        return self.fc2(self.relu(out)[:, -1, :])


class GRUModelS(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.gru = nn.GRU(128, 64, 1, batch_first=True)
        self.fc2 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.fc1(x))
        out, _ = self.gru(out)
        return self.fc2(self.relu(out)[:, -1, :])


class Modelmu(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x))[:, -1, :])


def make_net(key, input_size, output_size):
    if key == 'mu':
        return Modelmu(input_size, output_size)
    if key.startswith('S'):
        return GRUModelS(input_size, output_size)
    return GRUModelPQ(input_size, output_size)


def spd(a, floor=1e-8):
    a = (a + a.transpose(-1, -2)) * 0.5
    if not torch.isfinite(a).all():
        raise FloatingPointError('Nonfinite covariance')
    w, v = torch.linalg.eigh(a)
    return (v * w.clamp_min(floor)[..., None, :]) @ v.transpose(-1, -2)


class Bundle:
    """Per-network causal window, normalization stats and output scale."""

    def __init__(self, entries, protocol):
        self.entries = entries
        self.protocol = protocol

    def keys(self):
        return list(self.entries)

    def to(self, device):
        for e in self.entries.values():
            e['net'].to(device)
            for k in ('mean', 'std', 'scale'):
                e[k] = e[k].to(device)
        return self

    def train(self, mode=True):
        for e in self.entries.values():
            e['net'].train(mode)
        return self

    def eval(self):
        return self.train(False)

    def parameters(self):
        for e in self.entries.values():
            yield from e['net'].parameters()

    def state(self):
        return dict(
            protocol=self.protocol,
            entries={
                k: dict(
                    state={n: p.detach().cpu().clone() for n, p in e['net'].state_dict().items()},
                    window=e['window'], input=e['input'], output=e['output'],
                    mean=e['mean'].cpu(), std=e['std'].cpu(), scale=e['scale'].cpu(),
                )
                for k, e in self.entries.items()
            },
        )


def save_bundle(path, bundle, metadata):
    torch.save(dict(bundle=bundle.state(), metadata=metadata), path)


def load_bundle(path_or_dict, device='cpu'):
    data = path_or_dict if isinstance(path_or_dict, dict) else torch.load(path_or_dict, map_location='cpu', weights_only=False)
    raw = data['bundle'] if 'bundle' in data else data
    entries = {}
    for k, e in raw['entries'].items():
        net = make_net(k, e['input'], e['output'])
        net.load_state_dict(e['state'])
        net.eval()
        entries[k] = dict(
            net=net, window=e['window'], input=e['input'], output=e['output'],
            mean=torch.as_tensor(e['mean'], dtype=torch.float32),
            std=torch.as_tensor(e['std'], dtype=torch.float32),
            scale=torch.as_tensor(e['scale'], dtype=torch.float32),
        )
    bundle = Bundle(entries, raw.get('protocol', {}))
    bundle.to(device)
    bundle.metadata = data.get('metadata', {})
    return bundle


def rollout(y, spec, bundle=None, learn_mix=False, learn_cov=False, collect=False,
            dtype=torch.float64, net_dtype=torch.float32, include_covariance_context=False):
    """Batched causal IMM. y: (B,T,m). Returns dict of stacked trajectories.

    With bundle=None and learn flags False this is the analytical teacher and
    must equal legacy consistent_imm.filter_imm. Learned outputs are proxy
    moments projected to SPD, exactly as in the legacy route.
    """
    y = torch.as_tensor(np.asarray(y) if not isinstance(y, torch.Tensor) else y.detach().cpu().numpy(), dtype=dtype)
    if y.ndim == 2:
        y = y[None]
    y = y.to(dtype)
    B, T, m = y.shape
    a = torch.as_tensor(np.asarray(spec.a), dtype=dtype)
    h = torch.as_tensor(np.asarray(spec.h), dtype=dtype)
    n, d, _ = a.shape
    q_nom = torch.as_tensor(np.asarray(spec.q), dtype=dtype)
    r_nom = spd(torch.as_tensor(np.asarray(spec.r), dtype=dtype))
    trans = torch.as_tensor(np.asarray(spec.transition), dtype=dtype)
    pinv_h = torch.as_tensor(np.linalg.pinv(np.asarray(spec.h)), dtype=dtype)
    if (learn_mix or learn_cov) and bundle is None:
        raise ValueError('Missing network bundle')
    if T < 3:
        raise ValueError('Trajectory too short')

    device = y.device
    a, h, q_nom, r_nom, trans, pinv_h = [t.to(device) for t in (a, h, q_nom, r_nom, trans, pinv_h)]
    eye = torch.eye(d, dtype=dtype, device=device)

    buffers = {}
    stats = {}
    if bundle is not None:
        for k, e in bundle.entries.items():
            buffers[k] = []
            stats[k] = (e['mean'].to(device=device, dtype=net_dtype),
                        e['std'].to(device=device, dtype=net_dtype),
                        e['scale'].to(device=device, dtype=net_dtype))

    def predict(key, feat):
        e = bundle.entries[key]
        buf = buffers[key]
        buf.append(feat)
        if len(buf) > e['window']:
            buf.pop(0)
        rows = [buf[0]] * (e['window'] - len(buf)) + buf
        v = torch.stack(rows, dim=1)
        mean, std, scale = stats[key]
        v = (v.to(net_dtype) - mean) / std
        # Legacy multiplies the output scale in FP64 after the FP32 network.
        out = e['net'](v).to(dtype) * scale.to(dtype)
        return out

    features = {}
    labels = {}

    def record(key, feat, label):
        features.setdefault(key, []).append(feat.detach())
        labels.setdefault(key, []).append(label.detach())

    x0 = y[:, 0] @ pinv_h.T
    x1 = y[:, 1] @ pinv_h.T
    xs = [x0, x1]
    branch = x1[:, None, :].expand(-1, n, -1).clone()
    previous = x0[:, None, :].expand(-1, n, -1).clone()
    cov = eye.expand(B, n, d, d).clone()
    u0 = torch.full((B, n), 1.0 / n, dtype=dtype, device=device)
    us = [u0, u0.clone()]
    fc0 = eye.expand(B, d, d)
    fcs = [fc0, fc0.clone()]

    for k in range(2, T):
        u = us[k - 1]
        raw = predict('mu', u).reshape(B, n, n) if learn_mix else trans.expand(B, n, n)
        dmat = raw.clamp_min(1e-12)
        joint = u[:, :, None] * (dmat / dmat.sum(-1, keepdim=True))
        prior = joint.sum(1)
        mix = joint / prior[:, None, :]
        mixed = torch.einsum('bij,bid->bjd', mix, branch)
        qfeat = xs[k - 1] - torch.einsum('bn,nij,bj->bi', us[k - 2], a, xs[k - 2])
        qr = predict('Q', qfeat).reshape(B, d, d) if learn_cov else q_nom.expand(B, d, d)
        q = spd(qr)
        if collect:
            record('Q', qfeat, q)
            record('mu', u, joint)
        updated, updated_cov, likes = [], [], []
        for j in range(n):
            delta = branch - mixed[:, j, None, :]
            p0 = torch.einsum('bi,biac->bac', mix[:, :, j],
                              cov + delta[:, :, :, None] * delta[:, :, None, :])
            pf = torch.cat([mixed[:, j] - previous[:, j], q.reshape(B, -1)], dim=-1)
            if include_covariance_context:
                pf = torch.cat([pf, p0.reshape(B, -1)], dim=-1)
            pr = predict(f'P{j}', pf).reshape(B, d, d) if learn_cov else a[j] @ p0 @ a[j].T + q
            pp = spd(pr)
            if collect:
                record(f'P{j}', pf, pp)
            pred = mixed[:, j] @ a[j].T
            v = y[:, k] - pred @ h.T
            if learn_cov:
                sf = torch.cat([pp.reshape(B, -1), v, y[:, k] - y[:, k - 1]], dim=-1)
                sr = predict(f'S{j}', sf).reshape(B, m, m)
                r = spd((sr + sr.transpose(-1, -2)) * 0.5 - h @ pp @ h.T)
            else:
                r = r_nom.expand(B, m, m)
            s = spd(h @ pp @ h.T + r)
            if collect:
                record(f'S{j}', torch.cat([pp.reshape(B, -1), v, y[:, k] - y[:, k - 1]], dim=-1), s)
            gain = torch.linalg.solve(s, h @ pp).transpose(-1, -2)
            z = pred + (gain @ v[:, :, None])[:, :, 0]
            ik = eye - gain @ h
            pc = spd(ik @ pp @ ik.transpose(-1, -2) + gain @ r @ gain.transpose(-1, -2))
            updated.append(z)
            updated_cov.append(pc)
            quad = (v * torch.linalg.solve(s, v[:, :, None])[:, :, 0]).sum(-1)
            logdet = torch.linalg.slogdet(s)[1]
            likes.append(-0.5 * (quad + logdet))
        logits = torch.stack(likes, dim=-1) + prior.clamp_min(1e-30).log()
        weights = torch.softmax(logits, dim=-1)
        previous = branch
        branch = torch.stack(updated, dim=1)
        cov = torch.stack(updated_cov, dim=1)
        xk = torch.einsum('bn,bnd->bd', weights, branch)
        xs.append(xk)
        us.append(weights)
        diff = branch - xk[:, None, :]
        fcs.append(torch.einsum('bn,bnac->bac', weights,
                                cov + diff[:, :, :, None] * diff[:, :, None, :]))
        if not torch.isfinite(xk).all() or xk.abs().max() > 1e10:
            raise FloatingPointError(f'Diverged at step {k}')
    out = dict(x=torch.stack(xs, dim=1), u=torch.stack(us, dim=1), fused_cov=torch.stack(fcs, dim=1))
    if collect:
        out['features'] = {k: torch.stack(v, dim=1) for k, v in features.items()}
        out['labels'] = {k: torch.stack(v, dim=1) for k, v in labels.items()}
    return out
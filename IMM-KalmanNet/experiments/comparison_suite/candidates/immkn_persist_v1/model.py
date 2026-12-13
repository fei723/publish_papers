"""IMM-KN v2: persistent GRU hidden state + Joint-QR-style noise features.

Same filter algebra and analytical path as immkn_distill_ft_v1 (parity with the
frozen numpy reference is mandatory). Differences: GRU networks carry hidden
state across the whole trajectory (reset per rollout call), all windows are 1,
and Q/S inputs append causal noise-identification features (normalized
innovation, normalized observation difference, log nominal/noise ratio, mode
probabilities). P inputs and the mu MLP are unchanged.
"""
import numpy as np
import torch
from torch import nn

from candidates.immkn_distill_ft_v1.model import Bundle, save_bundle, spd


class GRUModelPQ(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.gru = nn.GRU(64, 128, 1, batch_first=True)
        self.fc2 = nn.Linear(128, output_size)
        self.relu = nn.ReLU()

    def forward(self, x, h):
        out = self.relu(self.fc1(x))
        out, h = self.gru(out[:, None, :], h[None])
        return self.fc2(self.relu(out[:, -1, :])), h[0]


class GRUModelS(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.gru = nn.GRU(128, 64, 1, batch_first=True)
        self.fc2 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()

    def forward(self, x, h):
        out = self.relu(self.fc1(x))
        out, h = self.gru(out[:, None, :], h[None])
        return self.fc2(self.relu(out[:, -1, :])), h[0]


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


def load_bundle(path_or_dict, device='cpu'):
    data = path_or_dict if isinstance(path_or_dict, dict) else torch.load(path_or_dict, map_location='cpu', weights_only=False)
    raw = data['bundle'] if 'bundle' in data else data
    entries = {}
    for k, e in raw['entries'].items():
        net = make_net(k, e['input'], e['output'])
        net.load_state_dict(e['state'])
        net.eval()
        entries[k] = dict(
            net=net, window=1, input=e['input'], output=e['output'],
            mean=torch.as_tensor(e['mean'], dtype=torch.float32),
            std=torch.as_tensor(e['std'], dtype=torch.float32),
            scale=torch.as_tensor(e['scale'], dtype=torch.float32),
        )
    bundle = Bundle(entries, raw.get('protocol', {}))
    bundle.to(device)
    bundle.metadata = data.get('metadata', {})
    return bundle


def feature_sizes(spec):
    n, d, _ = np.asarray(spec.a).shape
    m = np.asarray(spec.h).shape[0]
    sizes = {'Q': (d + 2 * m + n + 1, d * d), 'mu': (n, n * n)}
    sizes.update({f'P{j}': (d + 2 * d * d, d * d) for j in range(n)})
    sizes.update({f'S{j}': (d * d + 4 * m + 2, m * m) for j in range(n)})
    return sizes


def rollout(y, spec, bundle=None, learn_mix=False, learn_cov=False, collect=False,
            dtype=torch.float64, net_dtype=torch.float32, include_covariance_context=False):
    """Batched causal IMM with persistent hidden state. y: (B,T,m).

    bundle=None with learn flags False is the analytical teacher and must equal
    the frozen legacy filter_imm. Extended noise features are recorded in
    collect mode but never feed back into the analytical recursion.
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
    r0diag = r_nom.diagonal(dim1=-2, dim2=-1)
    r0mean = r0diag.mean()

    stats = {}
    hidden = {}
    if bundle is not None:
        for k, e in bundle.entries.items():
            stats[k] = (e['mean'].to(device=device, dtype=net_dtype),
                        e['std'].to(device=device, dtype=net_dtype),
                        e['scale'].to(device=device, dtype=net_dtype))
            if hasattr(e['net'], 'gru'):
                hidden[k] = torch.zeros(B, e['net'].gru.hidden_size, dtype=net_dtype, device=device)

    def predict(key, feat):
        e = bundle.entries[key]
        mean, std, scale = stats[key]
        v = (feat.to(net_dtype) - mean) / std
        if key == 'mu':
            out = e['net'](v[:, None, :])
        else:
            out, hidden[key] = e['net'](v, hidden[key])
        return out.to(dtype) * scale.to(dtype)

    features = {}
    labels = {}

    def record(key, feat, label):
        features.setdefault(key, []).append(feat.detach())
        labels.setdefault(key, []).append(label)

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
    prev_innov_norm = torch.zeros(B, m, dtype=dtype, device=device)
    prev_logratio = torch.zeros(B, dtype=dtype, device=device)

    for k in range(2, T):
        u = us[k - 1]
        raw = predict('mu', u).reshape(B, n, n) if learn_mix else trans.expand(B, n, n)
        dmat = raw.clamp_min(1e-12)
        joint = u[:, :, None] * (dmat / dmat.sum(-1, keepdim=True))
        prior = joint.sum(1)
        mix = joint / prior[:, None, :]
        mixed = torch.einsum('bij,bid->bjd', mix, branch)
        dy = y[:, k] - y[:, k - 1]
        dy_norm = dy / (2 * r0diag).sqrt()
        qfeat = xs[k - 1] - torch.einsum('bn,nij,bj->bi', us[k - 2], a, xs[k - 2])
        qfeat_ext = torch.cat([qfeat, prev_innov_norm, dy_norm, prev_logratio[:, None], u], dim=-1)
        qr = predict('Q', qfeat_ext).reshape(B, d, d) if learn_cov else q_nom.expand(B, d, d)
        q = spd(qr)
        if collect:
            record('Q', qfeat_ext, q)
            record('mu', u, joint)
        updated, updated_cov, likes = [], [], []
        vnorms, logratios = [], []
        for j in range(n):
            delta = branch - mixed[:, j, None, :]
            p0 = torch.einsum('bi,biac->bac', mix[:, :, j],
                              cov + delta[:, :, :, None] * delta[:, :, None, :])
            pf = torch.cat([mixed[:, j] - previous[:, j], q.reshape(B, -1)], dim=-1)
            if collect or include_covariance_context:
                pf = torch.cat([pf, p0.reshape(B, -1)], dim=-1)
            pr = predict(f'P{j}', pf).reshape(B, d, d) if learn_cov else a[j] @ p0 @ a[j].T + q
            pp = spd(pr)
            if collect:
                record(f'P{j}', pf, pp)
            pred = mixed[:, j] @ a[j].T
            v = y[:, k] - pred @ h.T
            s_nom = h @ pp @ h.T + r_nom
            sdiag = s_nom.diagonal(dim1=-2, dim2=-1)
            vnorm = v / sdiag.sqrt()
            logratio = (sdiag.mean(-1) / r0mean).log()
            vnorms.append(vnorm)
            logratios.append(logratio)
            sf = torch.cat([pp.reshape(B, -1), v, dy, vnorm, dy_norm,
                            logratio[:, None], prior[:, j:j + 1]], dim=-1)
            if learn_cov:
                sr = predict(f'S{j}', sf).reshape(B, m, m)
                r = spd((sr + sr.transpose(-1, -2)) * 0.5 - h @ pp @ h.T)
            else:
                r = r_nom.expand(B, m, m)
            s = spd(h @ pp @ h.T + r)
            if collect:
                record(f'S{j}', sf, s)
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
        prev_innov_norm = torch.einsum('bn,bnm->bm', weights, torch.stack(vnorms, dim=1))
        prev_logratio = torch.einsum('bn,bn->b', weights, torch.stack(logratios, dim=1))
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
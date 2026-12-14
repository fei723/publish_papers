"""NCLT controlled/masked adaptation of persistent IMM-KN v2.

Same networks, IMM interaction and Joseph update; measured heading/wheel speed
provide affine control inputs. Missing GPS performs prediction only, freezes
measurement-driven recurrent memory, and never treats a held GPS as new data.
This is NOT raw-IMU strapdown mechanization or an inferred-heading EKF.
"""
import numpy as np
import torch

from .covariance import spectral_floor as spd


def rollout(y, spec, bundle=None, learn_mix=False, learn_cov=False, collect=False,
            controls=None, valid=None, adaptive=False,
            dtype=torch.float64, net_dtype=torch.float32, include_covariance_context=False):
    """Controlled, GPS-masked IMM; analytical path has independent Numpy tests.

    Controls[k] acts on incoming interval k-1 -> k. All variants share the
    first-two-frame warm start; only measured positions/motion initialize it.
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

    if controls is None:
        raise ValueError("NCLT requires wheel/IMU controls")
    controls = torch.as_tensor(controls, dtype=dtype)
    if controls.ndim == 2: controls = controls[None]
    valid = torch.isfinite(y).all(-1) if valid is None else torch.as_tensor(valid, dtype=torch.bool)
    if valid.ndim == 1: valid = valid[None]
    if not valid[:, 0].all(): raise ValueError("Initialize from first valid GPS")
    y = torch.nan_to_num(y)
    scales = torch.tensor([.9, 1., 1.1], dtype=dtype)
    speed = controls[..., :2].mean(-1)
    vx = speed[..., None]*scales*controls[..., 2, None].cos()
    vy = speed[..., None]*scales*controls[..., 2, None].sin()
    bias = torch.stack([vx, vy, vx, vy, controls[..., 2, None].expand_as(vx), controls[..., 3, None].expand_as(vx)], -1)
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
            out, new_hidden = e['net'](v, hidden[key])
            hidden[key] = torch.where(valid[:, k, None], new_hidden, hidden[key])
        return out.to(dtype) * scale.to(dtype)

    features = {}
    labels = {}

    def record(key, feat, label):
        features.setdefault(key, []).append(feat.detach())
        labels.setdefault(key, []).append(label)

    x0 = y[:, 0] @ pinv_h.T
    x0 = torch.cat([x0[:, :2], bias[:, 0, 1, 2:]], -1)
    first_pred = x0 @ a[1].T + bias[:, 1, 1]
    x1 = torch.where(valid[:, 1, None], y[:, 1] @ pinv_h.T, first_pred)
    x1 = torch.cat([x1[:, :2], bias[:, 1, 1, 2:]], -1)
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

    old_y = torch.where(valid[:, 1, None], y[:, 1], y[:, 0])
    r_adapt = r_nom.expand(B, m, m).clone()
    for k in range(2, T):
        u = us[k - 1]
        raw = predict('mu', u).reshape(B, n, n) if learn_mix else trans.expand(B, n, n)
        dmat = raw.clamp_min(1e-12)
        joint = u[:, :, None] * (dmat / dmat.sum(-1, keepdim=True))
        prior = joint.sum(1)
        mix = joint / prior[:, None, :]
        mixed = torch.einsum('bij,bid->bjd', mix, branch)
        active = valid[:, k]
        dy = torch.where(active[:, None], y[:, k] - old_y, torch.zeros_like(old_y))
        dy_norm = dy / (2 * r0diag).sqrt()
        qfeat = xs[k - 1] - torch.einsum('bn,nij,bj->bi', us[k - 2], a, xs[k - 2])
        qfeat = qfeat - torch.einsum('bn,bnd->bd', us[k - 2], bias[:, k-1])
        qfeat_ext = torch.cat([qfeat, prev_innov_norm, dy_norm, prev_logratio[:, None], u], dim=-1)
        qr = predict('Q', qfeat_ext).reshape(B, d, d) if learn_cov else q_nom.expand(B, d, d)
        q = torch.where(active[:, None, None], spd(qr), q_nom.expand(B, d, d))
        if collect:
            record('Q', qfeat_ext, q)
            record('mu', u, joint)
        updated, updated_cov, likes = [], [], []
        raw_innovations, projected_cov = [], []
        vnorms, logratios = [], []
        for j in range(n):
            delta = branch - mixed[:, j, None, :]
            p0 = torch.einsum('bi,biac->bac', mix[:, :, j],
                              cov + delta[:, :, :, None] * delta[:, :, None, :])
            pf = torch.cat([mixed[:, j] - previous[:, j], q.reshape(B, -1)], dim=-1)
            if collect or include_covariance_context:
                pf = torch.cat([pf, p0.reshape(B, -1)], dim=-1)
            pr = predict(f'P{j}', pf).reshape(B, d, d) if learn_cov else a[j] @ p0 @ a[j].T + q
            pp = torch.where(active[:, None, None], spd(pr), spd(a[j] @ p0 @ a[j].T + q))
            if collect:
                record(f'P{j}', pf, pp)
            pred = mixed[:, j] @ a[j].T + bias[:, k, j]
            v = torch.where(active[:, None], y[:, k] - pred @ h.T, torch.zeros_like(old_y))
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
                r = r_adapt if adaptive else r_nom.expand(B, m, m)
            s = spd(h @ pp @ h.T + r)
            if collect:
                record(f'S{j}', sf, s)
            gain = torch.linalg.solve(s, h @ pp).transpose(-1, -2)
            z = pred + (gain @ v[:, :, None])[:, :, 0]
            ik = eye - gain @ h
            pc = spd(ik @ pp @ ik.transpose(-1, -2) + gain @ r @ gain.transpose(-1, -2))
            pc = torch.where(active[:, None, None], pc, pp)
            raw_innovations.append(v)
            projected_cov.append(h @ pp @ h.T)
            updated.append(z)
            updated_cov.append(pc)
            quad = (v * torch.linalg.solve(s, v[:, :, None])[:, :, 0]).sum(-1)
            logdet = torch.linalg.slogdet(s)[1]
            likes.append(torch.where(active, -0.5 * (quad + logdet), torch.zeros_like(quad)))
        logits = torch.stack(likes, dim=-1) + prior.clamp_min(1e-30).log()
        weights = torch.softmax(logits, dim=-1)
        prev_innov_norm = torch.einsum('bn,bnm->bm', weights, torch.stack(vnorms, dim=1))
        prev_logratio = torch.einsum('bn,bn->b', weights, torch.stack(logratios, dim=1))
        if adaptive:
            vv = torch.stack(raw_innovations, 1)
            hp = torch.stack(projected_cov, 1)
            empirical = torch.einsum('bn,bnij->bij', weights, vv[..., :, None] * vv[..., None, :] - hp)
            diagonal = empirical.diagonal(dim1=-2, dim2=-1).clamp(.1*r0diag, 10*r0diag)
            r_adapt = torch.where(active[:, None, None], .98*r_adapt + .02*torch.diag_embed(diagonal), r_adapt)
        prev_innov_norm = torch.where(active[:, None], prev_innov_norm, torch.zeros_like(prev_innov_norm))
        prev_logratio = torch.where(active, prev_logratio, torch.zeros_like(prev_logratio))
        old_y = torch.where(active[:, None], y[:, k], old_y)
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
# Reuse the exact v2 network definitions and serialization (no architecture change).
from candidates.immkn_persist_v1.model import make_net, load_bundle, feature_sizes

"""Numpy mirror of the v2 learned-mode semantics for parity checking only.

Copies the frozen revision/consistent_imm.filter_imm algebra verbatim (that
file is hash-frozen and must not be modified) and extends Q/S feature vectors
exactly as candidates/immkn_persist_v1/model.py does. The injected predictor
owns any persistent hidden state; this recursion stays stateless per call.
"""
import numpy as np

from revision.consistent_imm import spd, joint_weights


def filter_imm_v2(y, spec, predictor=None, learn_mix=False, learn_cov=False,
                  collect=False, include_covariance_context=False):
    if predictor is not None and hasattr(predictor, 'reset'):
        predictor.reset()
    features = {}
    labels = {}

    def record(key, feature, label):
        features.setdefault(key, []).append(np.asarray(feature).copy())
        labels.setdefault(key, []).append(np.asarray(label).ravel().copy())

    y = np.asarray(y, float)
    a = np.asarray(spec.a)
    h = spec.h
    n, d, _ = a.shape
    m = h.shape[0]
    length = len(y)
    if y.shape != (length, m) or length < 3 or not np.isfinite(y).all():
        raise ValueError('Invalid observations')
    if (learn_mix or learn_cov) and predictor is None:
        raise ValueError('Missing network')
    x = np.zeros((length, d))
    x[:2] = y[:2] @ np.linalg.pinv(h).T
    branch = np.tile(x[1], (n, 1))
    previous = np.tile(x[0], (n, 1))
    cov = np.tile(np.eye(d), (n, 1, 1))
    u_hist = np.full((length, n), 1 / n)
    fused_cov = np.tile(np.eye(d), (length, 1, 1))
    rbase = spd(spec.r)
    r0diag = np.diag(rbase)
    r0mean = r0diag.mean()
    prev_innov_norm = np.zeros(m)
    prev_logratio = 0.0
    for k in range(2, length):
        u = u_hist[k - 1]
        raw = predictor('mu', u).reshape(n, n) if learn_mix else np.asarray(spec.transition)
        joint = joint_weights(raw, u)
        prior = joint.sum(0)
        mix = joint / prior
        mixed = mix.T @ branch
        dy = y[k] - y[k - 1]
        dy_norm = dy / np.sqrt(2 * r0diag)
        qfeat = x[k - 1] - np.einsum('j,jab,b->a', u_hist[k - 2], a, x[k - 2])
        qfeat_ext = np.r_[qfeat, prev_innov_norm, dy_norm, prev_logratio, u]
        qr = predictor('Q', qfeat_ext).reshape(d, d) if learn_cov else spec.q
        q = spd(qr)
        if collect:
            record('Q', qfeat_ext, q)
            record('mu', u, joint)
        updated = []
        updated_cov = []
        likes = []
        vnorms = []
        logratios = []
        for j in range(n):
            delta = branch - mixed[j]
            p0 = np.einsum('i,iab->ab', mix[:, j], cov + delta[:, :, None] * delta[:, None, :])
            pf = np.r_[mixed[j] - previous[j], q.ravel()]
            if collect or include_covariance_context:
                pf = np.r_[pf, p0.ravel()]
            pr = predictor(f'P{j}', pf).reshape(d, d) if learn_cov else a[j] @ p0 @ a[j].T + q
            pp = spd(pr)
            if collect:
                record(f'P{j}', pf, pp)
            pred = a[j] @ mixed[j]
            v = y[k] - h @ pred
            s_nom = h @ pp @ h.T + rbase
            sdiag = np.diag(s_nom)
            vnorm = v / np.sqrt(sdiag)
            logratio = np.log(sdiag.mean() / r0mean)
            vnorms.append(vnorm)
            logratios.append(logratio)
            sf = np.r_[pp.ravel(), v, dy, vnorm, dy_norm, logratio, prior[j]]
            if learn_cov:
                sr = predictor(f'S{j}', sf).reshape(m, m)
                r = spd((sr + sr.T) * .5 - h @ pp @ h.T)
            else:
                r = rbase
            s = spd(h @ pp @ h.T + r)
            if collect:
                record(f'S{j}', sf, s)
            gain = np.linalg.solve(s, h @ pp).T
            z = pred + gain @ v
            ik = np.eye(d) - gain @ h
            pc = spd(ik @ pp @ ik.T + gain @ r @ gain.T)
            updated.append(z)
            updated_cov.append(pc)
            likes.append(-.5 * (v @ np.linalg.solve(s, v) + np.linalg.slogdet(s)[1]))
        logits = np.asarray(likes) + np.log(prior)
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        prev_innov_norm = weights @ np.asarray(vnorms)
        prev_logratio = float(weights @ np.asarray(logratios))
        previous = branch
        branch = np.asarray(updated)
        cov = np.asarray(updated_cov)
        x[k] = weights @ branch
        u_hist[k] = weights
        diff = branch - x[k]
        fused_cov[k] = np.einsum('i,iab->ab', weights, cov + diff[:, :, None] * diff[:, None, :])
        if not np.isfinite(x[k]).all() or np.max(abs(x[k])) > 1e10:
            raise FloatingPointError('Diverged')
    if collect:
        return ({k: np.asarray(v) for k, v in features.items()},
                {k: np.asarray(v) for k, v in labels.items()})
    return x, u_hist, fused_cov
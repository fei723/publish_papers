"""Causal window IMM experiment. Independent of the legacy inference path.

All ablations use the same initialization, feature definitions and SPD projection.
Networks learn supervised covariance/mixing targets, not an end-to-end state loss.
"""

from collections import deque

import numpy as np
import torch
from torch import nn

from function import GRUModelP, GRUModelQ, GRUModelS, Modelmu

DT = 0.1
SEG_TO_MODEL = np.array([3, 0, 1, 2])


def models():
    cv = np.eye(4)
    cv[0, 1] = cv[2, 3] = DT
    result = [cv]
    for w in (2.0, -2.0):
        s, c = np.sin(w * DT), np.cos(w * DT)
        result.append(
            np.array(
                [
                    [1, s / w, 0, -(1 - c) / w],
                    [0, c, 0, -s],
                    [0, (1 - c) / w, 1, s / w],
                    [0, s, 0, c],
                ]
            )
        )
    damp = cv.copy()
    damp[1, 1] = damp[3, 3] = 0.2
    result.append(damp)
    return np.array(result), np.eye(4)[[0, 2]], np.full((4, 4), 0.02) + np.eye(4) * 0.92


def spd(matrix, floor=1e-7):
    matrix = (matrix + matrix.T) * 0.5
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Nonfinite covariance prediction")
    eig, vec = np.linalg.eigh(matrix)
    return (vec * np.maximum(eig, floor)) @ vec.T


def causal_windows(features, length):
    """One trajectory only; repeat the first available feature at startup."""
    if length < 1 or len(features) == 0:
        raise ValueError("Positive window length and nonempty trajectory required")
    indices = np.maximum(
        np.arange(len(features))[:, None] + np.arange(1 - length, 1), 0
    )
    return features[indices]


def q_targets(x, seg, mode="global", window=10):
    """Offline supervision. Local targets use only residuals up to time k."""
    a, _, _ = models()
    residual = x[1:] - np.einsum("tij,tj->ti", a[SEG_TO_MODEL[seg[:-1]]], x[:-1])
    if mode not in ("global", "local"):
        raise ValueError(mode)
    targets = []
    for k in range(len(x)):
        block = residual if mode == "global" else residual[max(0, k - window) : k]
        cov = np.cov(block.T) if len(block) > 1 else np.eye(4) * 1e-6
        targets.append(spd(cov, 1e-8))
    return np.array(targets)


def initial_states(y):
    # Same observed initialization for learned and analytical filters; no truth.
    x = np.zeros((2, 4))
    x[:, [0, 2]] = y[:2]
    return x


class Predictor:
    """A separate causal cache per network, reset for each filter trajectory."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.buffers = {}

    def __call__(self, name, feature):
        entry = self.bundle[name]
        buf = self.buffers.setdefault(name, deque(maxlen=entry["window"]))
        buf.append(np.asarray(feature).copy())
        rows = [buf[0]] * (entry["window"] - len(buf)) + list(buf)
        x = (np.asarray(rows) - entry["mean"]) / entry["std"]
        net = entry["net"]
        device = next(net.parameters()).device
        with torch.inference_mode():
            value = net(torch.as_tensor(x, dtype=torch.float32, device=device)[None])
        return value[0].cpu().numpy().astype(float) * entry["scale"]


def filter_imm(y, q, bundle=None, transition=None, r=None, collect=False):
    """Shared analytical/learned IMM loop; optionally record network inputs.

    q may be one fixed covariance or an offline teacher covariance sequence.
    Learned inference never reads q; it estimates Q from its past states.
    """
    a, c, default_transition = models()
    transition = default_transition if transition is None else transition
    r = np.eye(2) * 0.02**2 if r is None else r
    x = np.zeros((len(y), 4))
    x[:2] = initial_states(y)
    u_hist = np.full((len(y), 4), 0.25)
    branch = np.tile(x[1], (4, 1))
    branch_prev = np.tile(x[0], (4, 1))
    cov = np.tile(np.eye(4) * 0.01, (4, 1, 1))
    predictor = Predictor(bundle) if bundle is not None else None
    features = {
        k: [] for k in ["Q", "mu"] + [f"{t}{j}" for t in ("P", "S") for j in range(4)]
    }
    labels = {k: [] for k in features}
    for k in range(2, len(y)):
        u = u_hist[k - 1]
        mu_feat = u.copy()
        d = (
            u[:, None] * transition
            if predictor is None
            else predictor("mu", mu_feat).reshape(4, 4)
        )
        d = np.maximum(d, 1e-12)
        prior = d.sum(0)
        mixing = d / prior
        mixed = mixing.T @ branch
        qfeat = x[k - 1] - np.einsum("j,jab,b->a", u_hist[k - 2], a, x[k - 2])
        if predictor is None:
            qk = q[k] if q.ndim == 3 else q
        else:
            qk = spd(predictor("Q", qfeat).reshape(4, 4))
        next_branch, next_cov, loglikes = [], [], []
        if collect:
            features["Q"].append(qfeat)
            labels["Q"].append(qk.flatten())
            features["mu"].append(mu_feat)
            labels["mu"].append(d.flatten())
        for j in range(4):
            diff = branch - mixed[j]
            p0 = np.einsum(
                "i,iab->ab", mixing[:, j], cov + diff[:, :, None] * diff[:, None, :]
            )
            pf = np.r_[mixed[j] - branch_prev[j], qk.flatten()]
            pp = (
                a[j] @ p0 @ a[j].T + qk
                if predictor is None
                else spd(predictor(f"P{j}", pf).reshape(4, 4))
            )
            pred = a[j] @ mixed[j]
            innovation = y[k] - c @ pred
            sf = np.r_[pp.flatten(), innovation, y[k] - y[k - 1]]
            ss = (
                c @ pp @ c.T + r
                if predictor is None
                else spd(predictor(f"S{j}", sf).reshape(2, 2))
            )
            ss = spd(ss)
            gain = np.linalg.solve(ss, c @ pp).T
            next_branch.append(pred + gain @ innovation)
            # Joseph form for analytical teacher/baselines. Learned P/S are predicted anew.
            ikc = np.eye(4) - gain @ c
            next_cov.append(spd(ikc @ pp @ ikc.T + gain @ r @ gain.T))
            loglikes.append(
                -0.5
                * (
                    innovation @ np.linalg.solve(ss, innovation)
                    + np.linalg.slogdet(ss)[1]
                )
            )
            if collect:
                features[f"P{j}"].append(pf)
                labels[f"P{j}"].append(pp.flatten())
                features[f"S{j}"].append(sf)
                labels[f"S{j}"].append(ss.flatten())
        logits = np.array(loglikes) + np.log(prior)
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        branch_prev, branch = branch, np.array(next_branch)
        cov = np.array(next_cov)
        u_hist[k] = weights
        x[k] = weights @ branch
        if not np.isfinite(x[k]).all():
            raise FloatingPointError(f"Nonfinite filter state at {k}")
    return (
        x,
        u_hist,
        {key: np.asarray(v) for key, v in features.items()},
        {key: np.asarray(v) for key, v in labels.items()},
    )


def build_records(trajectories, q_mode, noise_seed, rollout_bundle=None):
    records = []
    for i, (x, seg) in enumerate(trajectories):
        y = x[:, [0, 2]] + np.random.default_rng(noise_seed + i).normal(
            0, 0.02, (len(x), 2)
        )
        q = q_targets(x, seg, q_mode)
        _, _, features, labels = filter_imm(y, q, collect=True)
        if rollout_bundle is not None:
            # Keep analytical teacher labels; substitute learner's actual inputs.
            _, _, features, _ = filter_imm(y, q, rollout_bundle, collect=True)
        records.append((features, labels))
    return records


def fit_bundle(train, validation, length, steps, seed=0, device="cpu", initial=None):
    """Validation selects per-network checkpoints; test data never enters here."""
    specs = {"Q": (GRUModelQ, 4, 16), "mu": (Modelmu, 4, 16)}
    specs.update({f"P{j}": (GRUModelP, 20, 16) for j in range(4)})
    specs.update({f"S{j}": (GRUModelS, 20, 4) for j in range(4)})
    bundle, losses = {}, {}
    for number, (name, (cls, ni, no)) in enumerate(specs.items()):
        torch.manual_seed(seed + number)
        window = 1 if name == "mu" else length
        f = np.concatenate([t[0][name] for t in train])
        mean, std = f.mean(0), np.maximum(f.std(0), 1e-5)
        target = np.concatenate([t[1][name] for t in train])
        scale = max(float(np.percentile(np.abs(target), 95)), 1e-8)
        net = cls(ni, 1, no) if name != "mu" else cls(ni, no)
        if initial is not None:
            entry = initial[name]
            mean, std, scale = entry["mean"], entry["std"], entry["scale"]
            net.load_state_dict(entry["net"].state_dict())
        net.to(device)

        def tensors(records):
            xx = np.concatenate(
                [causal_windows((t[0][name] - mean) / std, window) for t in records]
            )
            yy = np.concatenate([t[1][name] / scale for t in records])
            return torch.tensor(xx, dtype=torch.float32, device=device), torch.tensor(
                yy, dtype=torch.float32, device=device
            )

        tx, ty = tensors(train)
        vx, vy = tensors(validation)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        best = float("inf")
        best_state = None
        best_step = 0
        for step in range(steps + 1):
            if step % 50 == 0 or step == steps:
                net.eval()
                with torch.no_grad():
                    score = (
                        sum(
                            float(
                                (net(vx[s : s + 256]) - vy[s : s + 256]).square().sum()
                            )
                            for s in range(0, len(vx), 256)
                        )
                        / vy.numel()
                    )
                if score < best:
                    best = score
                    best_step = step
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                    }
            if step == steps:
                break
            net.train()
            index = torch.randint(len(tx), (min(256, len(tx)),), device=device)
            loss = (net(tx[index]) - ty[index]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        net.load_state_dict(best_state)
        net.cpu().eval()
        bundle[name] = dict(net=net, window=window, mean=mean, std=std, scale=scale)
        losses[name] = dict(validation_mse=best, best_step=best_step)
        print(f"{name}: val={best:.5g}, step={best_step}", flush=True)
    return bundle, losses


def save_bundle(path, bundle, metadata):
    states = {
        name: {
            **{k: v for k, v in entry.items() if k != "net"},
            "state_dict": entry["net"].state_dict(),
        }
        for name, entry in bundle.items()
    }
    torch.save(dict(networks=states, metadata=metadata), path)


def load_bundle(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    bundle = {}
    for name, entry in saved["networks"].items():
        if name == "mu":
            net = Modelmu(4, 16)
        elif name == "Q":
            net = GRUModelQ(4, 1, 16)
        elif name.startswith("P"):
            net = GRUModelP(20, 1, 16)
        else:
            net = GRUModelS(20, 1, 4)
        net.load_state_dict(entry["state_dict"])
        net.eval()
        bundle[name] = {
            **{k: v for k, v in entry.items() if k != "state_dict"},
            "net": net,
        }
    return bundle, saved["metadata"]

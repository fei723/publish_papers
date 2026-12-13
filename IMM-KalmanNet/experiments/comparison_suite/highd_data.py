"""highD v1.0 import and loader: real highway trajectories + artificial noise.

Protocol is declared in inputs/highd_v1/processed/protocol.json BEFORE any
evaluation (model family, noise, recording-disjoint splits, seeds). Raw CSVs
stay out of git; processed npz + protocol + hashes are the frozen artifacts.
Reference_code stays untouched; the CT matrix formula mirrors cvct_core.
"""
import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / 'inputs/highd_v1/processed'
RAW = ROOT / 'inputs/highd_v1/raw'
ZIP = ROOT.parent.parent / 'highD-dataset-v1.0(1).zip'

DT = 0.04
OMEGA = 0.02
R_SIGMA = 0.5
MIN_FRAMES = 200
COUNTS = dict(train=30, validation=12, test=50)
POOLS = dict(train=(1, 40), validation=(41, 50), test=(51, 60))
SEED = 17


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def make_models():
    T = DT
    a_cv = np.array([[1, T, 0, 0], [0, 1, 0, 0], [0, 0, 1, T], [0, 0, 0, 1]], float)

    def ct(omega):
        s, c = math.sin(omega * T), math.cos(omega * T)
        return np.array([[1, s / omega, 0, -(1 - c) / omega],
                         [0, c, 0, -s],
                         [0, (1 - c) / omega, 1, s / omega],
                         [0, s, 0, c]], float)

    a = np.stack([a_cv, ct(OMEGA), ct(-OMEGA)])
    h = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], float)
    return a, h


def import_highd(zip_path=ZIP, out_dir=PROCESSED):
    out_dir = Path(out_dir)
    raw = out_dir.parent / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    corrupt = []
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(('_tracks.csv', '_tracksMeta.csv'))]
        for n in names:
            target = raw / Path(n).name
            if target.exists() and target.stat().st_size == 0:
                target.unlink()
            if not target.exists():
                try:
                    with z.open(n) as src, open(target, 'wb') as dst:
                        dst.write(src.read())
                except zipfile.BadZipFile:
                    target.unlink(missing_ok=True)
                    corrupt.append(Path(n).name)
    excluded = sorted({int(n[:2]) for n in corrupt if n.endswith('_tracks.csv')})
    eligible = {split: [] for split in COUNTS}
    for rec in range(1, 61):
        if rec in excluded:
            continue
        meta = pd.read_csv(raw / f'{rec:02d}_tracksMeta.csv')
        ok = meta[(meta['class'] == 'Car') & (meta.numFrames >= MIN_FRAMES)]
        split = next(s for s, (lo, hi) in POOLS.items() if lo <= rec <= hi)
        for row in ok.itertuples():
            eligible[split].append((rec, int(row.id), int(row.numFrames), int(row.numLaneChanges)))
    rng = np.random.default_rng(SEED)
    selected = {}
    for split, count in COUNTS.items():
        idx = rng.choice(len(eligible[split]), count, replace=False)
        selected[split] = [eligible[split][i] for i in sorted(idx)]
    by_rec = {}
    for split, rows in selected.items():
        for rec, tid, nf, nlc in rows:
            by_rec.setdefault(rec, []).append((split, tid, nf, nlc))
    records = {split: [] for split in COUNTS}
    for rec, items in sorted(by_rec.items()):
        tracks = pd.read_csv(raw / f'{rec:02d}_tracks.csv')
        for split, tid, nf, nlc in items:
            g = tracks[tracks.id == tid].sort_values('frame')
            assert len(g) == nf, f'frame count mismatch {rec}/{tid}'
            x = g[['x', 'xVelocity', 'y', 'yVelocity']].to_numpy(float)
            records[split].append(dict(id=f'{rec:02d}_{tid}', x=x, mode=None,
                                       recording=rec, track_id=tid, numLaneChanges=nlc))
    for split in COUNTS:
        records[split].sort(key=lambda r: r['id'])
        np.savez_compressed(out_dir / f'{split}.npz',
                            **{f'x{i:03d}': r['x'] for i, r in enumerate(records[split])})
        (out_dir / f'{split}_meta.json').write_text(json.dumps(
            [{k: v for k, v in r.items() if k != 'x'} for r in records[split]], indent=2) + '\n')
    protocol = dict(
        source='highD v1.0 (https://www.highd-dataset.com), drone highway trajectories, 25 Hz native',
        zip_sha256=sha256(zip_path),
        state=['x', 'xVelocity', 'y', 'yVelocity'], position=[0, 2], dt=DT,
        models=['CV', f'CT(omega=+{OMEGA})', f'CT(omega=-{OMEGA})'],
        omega_rationale='lane-change lateral accel ~0.6 m/s^2 / speed ~30 m/s',
        observation='position only, artificial noise R=0.5^2*I, per-trajectory factor uniform(0.5,1.5)',
        selection=dict(vehicle_class='Car', min_frames=MIN_FRAMES,
                       recording_pools=POOLS, counts=COUNTS, sampling_seed=SEED,
                       lane_change_share='natural (not stratified)'),
        data_integrity=dict(corrupt_zip_entries=corrupt, excluded_recordings=excluded,
                            note='CRC-32 failure in source zip; excluded before sampling/evaluation'),
        noise_seeds=dict(train=21000, validation=31000, test=81000, test_stride=100),
        calibration='nominal Q/transition from training residuals (frozen calibration logic); teacher per-trajectory Q from truth residuals',
        skip_first_frames=2,
        status='exploratory single-seed development; viewed holdout, not blind',
        selected={s: [dict(recording=r, track_id=t, numFrames=n, numLaneChanges=l)
                      for r, t, n, l in rows] for s, rows in selected.items()},
    )
    (out_dir / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    manifest = {p.name: sha256(p) for p in sorted(out_dir.iterdir()) if p.name != 'SHA256.json'}
    (out_dir / 'SHA256.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('imported:', {s: len(records[s]) for s in COUNTS}, '->', out_dir)


def extend_train(extra=70, seed=18, out_dir=PROCESSED):
    """Append disjoint training tracks (frozen 30/12/50 artifacts untouched)."""
    out_dir = Path(out_dir)
    raw = out_dir.parent / 'raw'
    protocol = json.loads((out_dir / 'protocol.json').read_text())
    excluded = set(protocol['data_integrity']['excluded_recordings'])
    existing = json.loads((out_dir / 'train_meta.json').read_text())
    have = {(m['recording'], m['track_id']) for m in existing}
    lo, hi = POOLS['train']
    eligible = []
    for rec in range(lo, hi + 1):
        if rec in excluded:
            continue
        meta = pd.read_csv(raw / f'{rec:02d}_tracksMeta.csv')
        ok = meta[(meta['class'] == 'Car') & (meta.numFrames >= MIN_FRAMES)]
        for row in ok.itertuples():
            if (rec, int(row.id)) not in have:
                eligible.append((rec, int(row.id), int(row.numFrames), int(row.numLaneChanges)))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(eligible), extra, replace=False)
    added = [eligible[i] for i in sorted(idx)]
    by_rec = {}
    for rec, tid, nf, nlc in added:
        by_rec.setdefault(rec, []).append((tid, nf, nlc))
    records = [dict(m) for m in existing]
    with np.load(out_dir / 'train.npz') as d:
        for i, m in enumerate(existing):
            records[i]['x'] = d[f'x{i:03d}']
    for rec, items in sorted(by_rec.items()):
        tracks = pd.read_csv(raw / f'{rec:02d}_tracks.csv')
        for tid, nf, nlc in items:
            g = tracks[tracks.id == tid].sort_values('frame')
            assert len(g) == nf, f'frame count mismatch {rec}/{tid}'
            records.append(dict(id=f'{rec:02d}_{tid}', x=g[['x', 'xVelocity', 'y', 'yVelocity']].to_numpy(float),
                                mode=None, recording=rec, track_id=tid, numLaneChanges=nlc))
    records.sort(key=lambda r: r['id'])
    np.savez_compressed(out_dir / 'train_ext.npz',
                        **{f'x{i:03d}': r['x'] for i, r in enumerate(records)})
    (out_dir / 'train_ext_meta.json').write_text(json.dumps(
        [{k: v for k, v in r.items() if k != 'x'} for r in records], indent=2) + '\n')
    ext_protocol = dict(
        base_protocol_sha256=sha256(out_dir / 'protocol.json'),
        purpose='Arm A: extend training 30->100; val/test unchanged; declared before training',
        extra_count=extra, sampling_seed=seed, disjoint_from_original=True,
        added=[dict(recording=r, track_id=t, numFrames=n, numLaneChanges=l) for r, t, n, l in added],
        total_train=len(records),
    )
    (out_dir / 'protocol_ext.json').write_text(json.dumps(ext_protocol, indent=2) + '\n')
    manifest = {p.name: sha256(p) for p in [out_dir / 'train_ext.npz', out_dir / 'train_ext_meta.json', out_dir / 'protocol_ext.json']}
    (out_dir / 'SHA256_ext.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('extended train:', len(records), '(added', extra, ') ->', out_dir)


def load_highd(base=None, extended=False):
    from revision.consistent_imm import Spec
    from revision.run_benchmark import calibration
    a, h = make_models()
    splits = {}
    for split in COUNTS:
        stem = 'train_ext' if (extended and split == 'train') else split
        with np.load(PROCESSED / f'{stem}.npz') as data:
            meta = json.loads((PROCESSED / f'{stem}_meta.json').read_text())
            splits[split] = [dict(m, x=data[f'x{i:03d}']) for i, m in enumerate(meta)]
    nominal = Spec(a, h, np.eye(3) * .9 + np.ones((3, 3)) * .033,
                   np.eye(4) * .01, np.eye(2) * R_SIGMA ** 2, (0, 2), 'highd')
    spec = calibration(nominal, splits['train'])
    protocol = json.loads((PROCESSED / 'protocol.json').read_text())
    source = dict(source='highD v1.0', protocol=protocol,
                  data_sha256=json.loads((PROCESSED / 'SHA256.json').read_text()))
    if extended:
        source['protocol_ext'] = json.loads((PROCESSED / 'protocol_ext.json').read_text())
        source['data_sha256_ext'] = json.loads((PROCESSED / 'SHA256_ext.json').read_text())
    return spec, splits['train'], splits['validation'], splits['test'], source


def observation_highd(rec, spec, seed):
    rng = np.random.default_rng(seed)
    factor = rng.uniform(0.5, 1.5)
    return rec['x'] @ spec.h.T + rng.multivariate_normal(
        np.zeros(len(spec.r)), spec.r * factor, size=len(rec['x']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--zip', type=Path, default=ZIP)
    p.add_argument('--output', type=Path, default=PROCESSED)
    a = p.parse_args()
    import_highd(a.zip, a.output)
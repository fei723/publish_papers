"""Real measurements, date-disjoint splits, train-only sensor calibration."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import numpy as np
from common import ROOT
from revision.consistent_imm import spd

DATA = ROOT/'inputs/filternet_datasets_v1/processed'


def load(sensor='gps'):
    if sensor not in ('gps', 'rtk'): raise ValueError(sensor)
    splits = {}
    hashes = {}
    for split in ('train', 'validation', 'test'):
        splits[split] = []
        for p in sorted((DATA/f'nclt_{sensor}'/split).glob('*.npz')):
            with np.load(p, allow_pickle=False) as z:
                # Paired GPS/RTK first-fix alignment without reference initialization.
                partner = DATA/f'nclt_{"rtk" if sensor == "gps" else "gps"}'/split/p.name
                with np.load(partner, allow_pickle=False) as other:
                    starts = np.flatnonzero(np.isfinite(z['observations']).all(-1)&np.isfinite(other['observations']).all(-1))
                if not len(starts): raise ValueError('No paired first fix: '+p.stem)
                begin = int(starts[0]); xy = z['truth']; heading = z['heading_truth']
                velocity = np.vstack([np.zeros(2), np.diff(xy, axis=0)])
                omega = np.r_[0, (np.diff(heading)+np.pi)%(2*np.pi)-np.pi]
                x = np.c_[xy, velocity, heading, omega][begin:]
                y = z['observations'][begin:].copy(); u = z['controls'][begin:].copy()
                if not np.isfinite(u).all(): raise ValueError('Invalid control')
                splits[split].append(dict(id=p.stem, x=x, y=y, controls=u, skipped_prefix=begin))
            hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
            hashes[str(partner.relative_to(ROOT))] = hashlib.sha256(partner.read_bytes()).hexdigest()
    assert [len(splits[k]) for k in splits] == [22, 2, 3]
    dates = [set(r['id'] for r in splits[k]) for k in splits]
    assert not any(dates[i]&dates[j] for i in range(3) for j in range(i))
    # Both GPS and RTK sensitivity runs use GPS training priors.
    calibration = splits['train'] if sensor == 'gps' else load('gps')[1]['train']
    qe, re = [], []
    for r in calibration:
        pred = predict(r['x'][:-1], r['controls'][1:])
        e = r['x'][1:]-pred; e[:,4] = (e[:,4]+np.pi)%(2*np.pi)-np.pi
        qe.append(e)
        mask = np.isfinite(r['y']).all(-1)
        re.append(r['y'][mask]-r['x'][mask,:2])
    qe, re = np.concatenate(qe), np.concatenate(re)
    a = np.zeros((3,6,6)); a[:,0,0] = a[:,1,1] = 1
    h = np.eye(6)[:2]
    transition = np.full((3,3), .025); np.fill_diagonal(transition, .95)
    spec = SimpleNamespace(a=a, h=h, q=spd(qe.T@qe/len(qe)), r=spd(re.T@re/len(re)),
                           transition=transition, position=(0,1), name='nclt')
    source = dict(sensor=sensor, calibration='GPS training dates only; second moments, not centered covariance',
                  dates={k:[r['id'] for r in v] for k,v in splits.items()}, sha256=hashes,
                  inputs='actual GPS/RTK, wheel left/right speed, IMU-provided heading and angular rate',
                  reference='provided SLAM-based ground_truth, not independent RTK truth',
                  propagation='affine map conditional on measured heading; not raw IMU strapdown/EKF',
                  dt_s=1., hypotheses=[.9,1.,1.1], initialization='paired first valid sensor position + measured motion; no truth initialization')
    return spec, splits, source


def predict(x, controls, scale=1.):
    speed = controls[:,:2].mean(-1)*scale
    vx, vy = speed*np.cos(controls[:,2]), speed*np.sin(controls[:,2])
    return np.c_[x[:,0]+vx, x[:,1]+vy, vx, vy, controls[:,2], controls[:,3]]


def clip(record, start=0, length=None, outage=0):
    end = len(record['y']) if length is None else min(start+length,len(record['y']))
    r = {k:record[k][start:end].copy() for k in ('x','y','controls')};r['id'] = record['id']
    if not np.isfinite(r['y'][0]).all(): raise ValueError('Clip must begin with valid measurement')
    # Purely measurement-based translation, used identically by all methods.
    origin = r['y'][0].copy();r['x'][:,:2] -= origin;r['y'] -= origin
    r['origin'] = origin
    if outage:
        t = max(2,int(.5*len(r['y'])));r['y'][t:min(len(r['y']),t+outage)] = np.nan
    return r

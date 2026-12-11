"""Portable data-only loader. No original ZIP, .pt cache or old experiment needed."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import numpy as np
from suite_paths import ROOT
from .synthetic import generate

DATA=Path(os.environ.get('IMM_CORE_DATA',ROOT.parent/'datasets/core_v1'))


@dataclass
class Spec:
    a: np.ndarray
    h: np.ndarray
    transition: np.ndarray
    q: np.ndarray
    r: np.ndarray
    position: tuple
    name: str


def read_spec(folder):
    d=json.loads((folder/'spec.json').read_text())
    return Spec(**{k:tuple(v) if k=='position' else v if k=='name' else np.array(v) for k,v in d.items()})


def nclt_state(truth,heading):
    velocity=np.vstack([np.zeros(2),np.diff(truth,axis=0)])
    omega=np.r_[0,(np.diff(heading)+np.pi)%(2*np.pi)-np.pi]
    return np.c_[truth,velocity,heading,omega]


def load_inputs(name,sensor='gps'):
    index=json.loads((DATA/'INDEX.json').read_text())
    folder=(DATA/index['datasets'][name]['folder']).resolve()
    # Only the compact dataset directory or its dataset sibling can be referenced.
    if not folder.is_relative_to(DATA.resolve().parent):
        raise ValueError('Dataset path escapes datasets root')
    spec=read_spec(folder)
    metadata=json.loads((folder/'source.json').read_text())
    if name=='cvct':
        config=json.loads((folder/'generator.json').read_text());splits={}
        for split,seeds in config['seeds'].items():
            splits[split]=[]
            for seed in seeds:
                x,mode=generate(spec.a,config['steps'],seed)
                splits[split].append(dict(id=seed,group=str(seed),x=x,mode=mode))
    elif name=='magni':
        manifest=json.loads((folder/'records.json').read_text());splits={s:[] for s in ('train','validation','test','external_test')}
        with np.load(folder/'records.npz',allow_pickle=False) as data:
            for r in manifest['records']:
                if r['agent']!='DARKO_Robot':
                    raise ValueError('Unexpected non-robot benchmark record')
                splits[r['split']].append(dict(id=r['id'],group=r['session'],x=data[r['key']].copy(),mode=None,reference=r))
    elif name=='mujoco':
        splits={}
        for split in ('train','validation','test'):
            info=json.loads((folder/f'{split}.json').read_text())
            with np.load(folder/f'{split}.npz',allow_pickle=False) as z:
                splits[split]=[dict(**r,x=z['state'][i].copy(),mode=z['mode'][i].copy()) for i,r in enumerate(info)]
    elif name=='nclt':
        if sensor not in ('gps','rtk'):
            raise ValueError(sensor)
        splits={}
        for split in ('train','validation','test'):
            splits[split]=[]
            for f in sorted((folder/split).glob('*.npz')):
                with np.load(f,allow_pickle=False) as z:
                    valid=np.isfinite(z['gps']).all(-1)&np.isfinite(z['rtk']).all(-1)
                    candidates=np.flatnonzero(valid)
                    if not len(candidates):
                        raise ValueError('No paired sensor initialization: '+f.name)
                    begin=int(candidates[0]);controls=z['controls'][begin:].copy()
                    if not np.isfinite(controls).all():
                        raise ValueError('Nonfinite controls')
                    splits[split].append(dict(id=f.stem,group=f.stem,x=nclt_state(z['truth'],z['heading_truth'])[begin:],
                        controls=controls,y=z[sensor][begin:].copy(),mode=None,skipped_prefix=begin))
        metadata.update(source=json.loads((folder/f'protocol_{sensor}.json').read_text()),sensor=sensor)
    else:
        raise ValueError(name)
    return spec,splits,metadata


def observation(record,spec,seed):
    rng=np.random.default_rng(seed)
    factor=rng.uniform(100/150,200/150) if spec.name=='cvct' else 1.
    return record['x']@spec.h.T+rng.multivariate_normal(np.zeros(spec.h.shape[0]),spec.r*factor,size=len(record['x']))

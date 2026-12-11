"""Shared inputs for every estimator; no test labels used in training/calibration."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from suite_paths import ROOT
from .compact import load_inputs, observation

CONFIG = json.loads((ROOT/'configs/core_matrix.json').read_text())


@dataclass
class Task:
    name: str
    spec: object
    splits: dict
    metadata: dict
    controlled: bool = False
    unit: float = 1.


def motion_labels(x, dt, settings=None):
    """Offline diagnostics from reference; never used as neural mode supervision."""
    s = settings or CONFIG['magni']['motion_diagnostics']
    window=max(1,int(round(s.get('heading_window_s',.5)/dt)))
    xy=x[:,[0,2]]
    past=np.maximum(0,np.arange(len(x))-window)
    duration=np.maximum(1,np.arange(len(x))-past)*dt
    velocity=(xy-xy[past])/duration[:,None]
    speed = np.linalg.norm(velocity,axis=-1)
    heading = np.arctan2(velocity[:,1],velocity[:,0])
    rate = ((heading-heading[past]+np.pi)%(2*np.pi)-np.pi)/duration
    labels = np.where(speed<s['stop_speed_m_s'],0,np.where(abs(rate)>s['turn_rate_rad_s'],2,1))
    # Ignore isolated frame-scale changes; never smooth the supplied reference.
    minimum = int(np.ceil(s['minimum_run_s']/dt))
    retained = np.zeros(3,dtype=int)
    start=0
    for end in range(1,len(labels)+1):
        if end==len(labels) or labels[end]!=labels[start]:
            if end-start>=minimum:
                retained[labels[start]] += end-start
            start=end
    names=['stop','straight','turn']
    return dict(frame_counts=dict(zip(names,retained.tolist())),motion_types=[n for n,c in zip(names,retained) if c],types_count=int((retained>0).sum()))


def load_task(name, sensor='gps'):
    spec,splits,metadata=load_inputs(name,sensor)
    if name=='magni':
        for records in splits.values():
            for r in records:
                r['motion']=motion_labels(r['x'],.1)
    unit=float(np.sqrt(np.exp(np.log(np.diag(spec.r)).mean())))
    return Task(name,spec,splits,metadata,name=='nclt',unit)


def observation_for(task, record, split, index, outage=0, trial=0):
    """Same observation/noise and fixed outage location for every method/seed."""
    if task.controlled:
        y=record['y'].copy()
    else:
        base=CONFIG['observation_seeds'][split]
        y=observation(record,task.spec,base+(100*index if split in ('test','external_test') else index)+trial)
    valid=np.isfinite(y).all(-1)
    controls=record.get('controls')
    if outage:
        if not task.controlled:
            raise ValueError('GPS outage is NCLT only')
        start=max(2,int(CONFIG['nclt']['outage_start_fraction']*len(y)))
        end=min(start+int(outage),len(y))
        original_count=int(valid[start:end].sum())
        valid[start:end]=False
    else:
        start=end=original_count=0
    return dict(y=y,valid=valid,controls=controls,outage_start=start,outage_end=end,removed_measurements=original_count)


def audit(task):
    splits={};seen={}
    for split,records in task.splits.items():
        groups=set()
        for r in records:
            identity=hashlib.sha256(np.ascontiguousarray(r['x']).tobytes()).hexdigest()
            if identity in seen:
                raise ValueError('Duplicate/cross-split record: '+str(r['id']))
            seen[identity]=split
            groups.add(r['group'])
        splits[split]=dict(records=len(records),groups=sorted(groups),samples=sum(len(r['x']) for r in records),length_min=min(len(r['x']) for r in records),length_max=max(len(r['x']) for r in records))
        if task.name=='magni':
            splits[split]['motion_combinations']={}
            for r in records:
                key='+'.join(r['motion']['motion_types']) or 'insufficient_duration'
                d=splits[split]['motion_combinations'];d[key]=d.get(key,0)+1
        if task.controlled:
            splits[split]['valid_gps_fraction']=float(np.mean(np.concatenate([np.isfinite(r['y']).all(-1) for r in records])))
    if task.name in ('magni','nclt'):
        names=list(splits)
        for i,left in enumerate(names):
            for right in names[i+1:]:
                if set(splits[left]['groups'])&set(splits[right]['groups']):
                    raise ValueError('Recording/date leakage')
    return dict(dataset=task.name,state_dim=task.spec.h.shape[1],observation_dim=task.spec.h.shape[0],models=len(task.spec.a),splits=splits,metadata=task.metadata)

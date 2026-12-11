"""Shared inputs for every estimator; no test labels used in training/calibration."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from common import ROOT, BASE, load, observation
from revision.consistent_imm import Spec
from tasks.sensor_datasets.runner import load_records
from tasks.sensor_datasets.models import Model, calibrate, state_truth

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
    if name in ('cvct','mujoco'):
        spec,tr,va,te,source = load(name,BASE)
        splits=dict(train=tr,validation=va,test=te)
        for records in splits.values():
            for r in records:
                r['group']=str(r['id'])
        metadata=dict(source=source,state_order=['x','vx','y','vy'],reference_velocity='generator state' if name=='cvct' else 'backward position difference, dt=.1')
    elif name=='magni':
        folder=(ROOT/CONFIG['magni']['source']).resolve()
        manifest=json.loads((folder/'records.json').read_text())
        # Reuse the validated split and fixed model set from the archived adapter.
        dt=.1
        cv=np.eye(4);cv[0,1]=cv[2,3]=dt
        matrices=[cv]
        for rate in (1.,-1.):
            sn,cs=np.sin(rate*dt),np.cos(rate*dt)
            matrices.append(np.array([[1,sn/rate,0,-(1-cs)/rate],[0,cs,0,-sn],[0,(1-cs)/rate,1,sn/rate],[0,sn,0,cs]]))
        damp=cv.copy();damp[1,1]=damp[3,3]=.2;matrices.append(damp)
        selected=json.loads((ROOT/CONFIG['magni']['calibration']).read_text())
        spec=Spec(np.array(matrices),np.eye(4)[[0,2]],np.array(selected['transition']),np.array(selected['q']),np.array(selected['r']),(0,2),'magni')
        splits={k:[] for k in ('train','validation','test','external_test')}
        with np.load(folder/'records.npz') as packed:
            for r in manifest['records']:
                x=packed[r['key']].copy()
                if r.get('agent')!='DARKO_Robot':
                    raise ValueError('Unexpected non-robot agent')
                splits[r['split']].append(dict(id=r['id'],group=r['session'],x=x,mode=None,reference=r,motion=motion_labels(x,.1)))
        metadata=dict(source='THOR-MAGNI official robot rigid-body centroid, artificial position noise',
            npz_sha256=hashlib.sha256((folder/'records.npz').read_bytes()).hexdigest(),
            calibration_sha256=hashlib.sha256((ROOT/CONFIG['magni']['calibration']).read_bytes()).hexdigest(),
            reference_velocity=manifest['velocity'],mode_labels='none; motion strata are diagnostic only')
    elif name=='nclt':
        if sensor not in ('gps','rtk'):
            raise ValueError(sensor)
        folder=ROOT/CONFIG['nclt']['source' if sensor=='gps' else 'paired_rtk_source']
        p=json.loads((folder/'protocol.json').read_text())
        records={k:load_records(folder,k) for k in ('train','validation','test')}
        model=Model(p)
        gpsfolder=ROOT/CONFIG['nclt']['source']
        gpsrecords={k:load_records(gpsfolder,k) for k in ('train','validation','test')}
        rtkfolder=ROOT/CONFIG['nclt']['paired_rtk_source']
        rtkrecords={k:load_records(rtkfolder,k) for k in ('train','validation','test')}
        q,r=calibrate(model,gpsrecords['train'])
        # Exact Jacobian of the supplied wheel/absolute-heading input map.
        A=np.zeros((3,6,6));A[:,0,0]=A[:,1,1]=1
        H=np.eye(6)[[0,1]]
        spec=Spec(A,H,np.eye(3)*.97+np.ones((3,3))*.01,q,r,(0,1),'nclt')
        splits={}
        for split,rows in records.items():
            splits[split]=[]
            paired_gps={r['date']:r for r in gpsrecords[split]}
            paired_rtk={r['date']:r for r in rtkrecords[split]}
            for rec in rows:
                gps=paired_gps[rec['date']];rtk=paired_rtk[rec['date']]
                np.testing.assert_array_equal(gps['truth'],rtk['truth'])
                np.testing.assert_array_equal(gps['controls'],rtk['controls'])
                common=np.isfinite(gps['observations']).all(-1)&np.isfinite(rtk['observations']).all(-1)
                indices=np.flatnonzero(common)
                if not len(indices):
                    raise ValueError('No GPS initialization: '+rec['date'])
                begin=int(indices[0])
                if not np.isfinite(rec['controls'][begin:]).all():
                    raise ValueError('Nonfinite wheel/IMU controls: '+rec['date'])
                splits[split].append(dict(id=rec['date'],group=rec['date'],x=state_truth(rec,'nclt')[begin:],
                    y=rec['observations'][begin:].copy(),controls=rec['controls'][begin:].copy(),mode=None,skipped_prefix=begin))
        metadata=dict(source=p,sensor=sensor,calibration_sensor='gps',paired_initialization='first jointly valid GPS and RTK; same timestamp for paired comparison',q_r_calibrated_on='GPS training dates only, kept fixed for RTK sensitivity',mode_labels='none',hypotheses=CONFIG['nclt']['hypotheses'])
    else:
        raise ValueError(name)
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

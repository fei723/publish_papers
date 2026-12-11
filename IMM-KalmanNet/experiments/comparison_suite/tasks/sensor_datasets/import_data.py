"""Keep original files and export explicitly aligned, framework-independent NPZ."""
import hashlib,json,pickle,re,shutil,subprocess
from pathlib import Path
import numpy as np


def dump(p,value):p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def arrays_hashes(x):return [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in x]


def convert(source,output):
    import torch
    source=Path(source).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    raw=output/'raw';processed=output/'processed';raw.mkdir();processed.mkdir();entries=[]
    for family,folder in [('lorenz','lorenz_data'),('nl_ucm','nl_ucm_data')]:
        for src in sorted((source/'data'/folder).rglob('*.pkl')):
            relative=src.relative_to(source/'data');dst=raw/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
            # Local, user-supplied repository data; conversion only. NPZ readers
            # do not unpickle or import FilterNet in subsequent evaluations.
            with src.open('rb') as f:data=pickle.load(f)
            match=re.search(r'q2_([^_]+)_r2_([^_]+)_',src.name)
            q,r=map(float,match.groups());name=f'{family}_q{q:g}_r{r:g}';target=processed/name;target.mkdir()
            seen=set();counts={};audit={}
            for old,new in [('train','train'),('val','validation'),('test','test')]:
                x=np.stack([np.asarray(z[0],float) for z in data[old]['data']]);y=np.stack([np.asarray(z[1],float) for z in data[old]['data']])
                if x.shape[:2]!=y.shape[:2]:raise ValueError('Unexpected source alignment')
                # Source saves X[1:] but Y[k]=h(X[k])+v. Align physical times
                # 1..T-1 without shifting based on observed test performance.
                truth=x[:,:-1].copy();observations=y[:,1:].copy()
                hs=arrays_hashes(truth)
                if seen.intersection(hs):raise ValueError('Overlapping source splits')
                seen.update(hs);counts[new]=len(x)
                np.savez_compressed(target/f'{new}.npz',truth=truth,observations=observations)
                if family=='lorenz':res=observations-truth
                else:res=observations-np.stack([np.linalg.norm(truth,axis=-1),np.arctan2(truth[...,1],truth[...,0])],-1)
                audit[new]=dict(trajectories=len(x),source_steps=x.shape[1],aligned_steps=truth.shape[1],truth_sha256=hs,measurement_residual_mse=np.mean(res**2,axis=(0,1)).tolist())
            protocol=dict(id=name,family=family,q2=q,r2=r,counts=counts,raw_file=str(dst.relative_to(output)),raw_sha256=digest(dst),
                alignment='source_X[:, :-1] paired with source_Y[:, 1:]; physical times1..T-1',
                dynamics='state-dependent matrix exponential Taylor order5, dt=.02' if family=='lorenz' else '2D rotation10deg/update, polar range/bearing observations',
                units='dimensionless',no_mode_labels=True,split_audit=audit,
                cross_noise_note='Each file retains its own provided trajectories/splits; cross-noise levels are not claimed paired.')
            dump(target/'protocol.json',protocol);entries.append(dict(id=name,family=family,folder=str(target.relative_to(output)),counts=counts))
    # Normal/RTK packages contain the same dates in different train/val order.
    for version in ['gps','rtk']:
        target=processed/f'nclt_{version}';target.mkdir();date_sets={};counts={}
        for old,new in [('train','train'),('val','validation'),('test','test')]:
            src=source/'data/nclt_fusion'/f'{old}{"_rtk" if version=="rtk" else ""}.pt';dst=raw/'nclt_fusion'/src.name;dst.parent.mkdir(exist_ok=True)
            shutil.copy2(src,dst);records=torch.load(src,map_location='cpu',weights_only=True);dates=[];dest=target/new;dest.mkdir()
            for rec in sorted(records,key=lambda z:z['data_date']):
                day=rec['data_date'];dates.append(day);imu=rec.get('imu_sensor',rec.get('imu'))
                if imu is None:raise ValueError('IMU field missing')
                truth=rec['ground_truth'].numpy();wheel=rec['wheel'].numpy();theta=rec['theta_gt'].numpy().reshape(-1)
                np.savez_compressed(dest/f'{day}.npz',truth=truth,observations=rec['filtered_gps'].numpy(),controls=wheel,
                    imu=imu.numpy(),heading_truth=theta,held_gps=rec['gps'].numpy(),filtered_wheel=rec['filtered_wheel'].numpy())
            date_sets[new]=set(dates);counts[new]=len(dates)
        if any(date_sets[a]&date_sets[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):raise ValueError('NCLT date leakage')
        protocol=dict(id=f'nclt_{version}',family='nclt',version=version,dt=1.,counts=counts,dates={s:sorted(v) for s,v in date_sets.items()},units='m',
            alignment='Source rowk controls cover the incoming interval; use controls[k] for prediction from rowk-1. No interpolated/future controls.',
            initialization='First valid GPS position plus measured wheel/IMU motion; source initial_state (truth-based) is excluded',
            inputs='wheel left/right speed and IMU-provided heading/angular rate; raw accelerometer mechanization is not implemented',
            imu_field_alias='source imu_sensor or imu accepted',missing='filtered_gps NaN denotes no new correction; preserve missing, do not fill zero',
            reference='provided SLAM-based ground_truth; RTK input is not substituted for independent ground truth')
        dump(target/'protocol.json',protocol);entries.append(dict(id=f'nclt_{version}',family='nclt',folder=str(target.relative_to(output)),counts=counts))
    snapshots=output/'source_snapshot';snapshots.mkdir()
    for name in ['README.md','datasets_tools/synthetic_datasets/models.py','datasets_tools/synthetic_datasets/gen_data.py','datasets_tools/synthetic_datasets/params.py','datasets_tools/nclt_fusion/preprocess.py','datasets_tools/nclt_fusion/README.md']:
        dest=snapshots/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,dest)
    commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD']).decode().strip()
    dump(output/'INDEX.json',dict(source='https://github.com/SongJgit/filternet.git',commit=commit,scope='Data and data-generation/preprocessing source only; no FilterNet model integration',entries=entries))
    manifest={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()};dump(output/'SHA256.json',manifest)
    print('Imported',len(entries),'settings; original files retained at',raw)

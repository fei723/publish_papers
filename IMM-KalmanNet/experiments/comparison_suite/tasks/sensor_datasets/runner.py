"""Import, audit and evaluate provided datasets; no neural training or random-net ranking."""
import argparse,csv,hashlib,json,zlib,importlib
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from .import_data import convert,dump
from .models import Model,calibrate
from .engine import run
ROOT=Path(__file__).resolve().parents[2]
METHODS=['EKF_calibrated','IMM_EKF_calibrated','IMM_EKF_adaptive','IMM_EKF_mismatched']


def verify(root):
    root=Path(root);manifest=json.loads((root/'SHA256.json').read_text())
    for name,sha in manifest.items():
        p=root/name
        if not p.resolve().is_relative_to(root.resolve()) or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise ValueError(name)
    index=json.loads((root/'INDEX.json').read_text());print('Verified',len(manifest),'files;',len(index['entries']),'dataset settings');return index


def load_records(folder,split):
    file=folder/f'{split}.npz'
    if file.exists():
        with np.load(file) as data:return [{key:data[key] for key in data.files}]
    rows=[]
    for f in sorted((folder/split).glob('*.npz')):
        with np.load(f) as data:rows.append(dict(date=f.stem,**{key:data[key] for key in data.files}))
    return rows


def scores(truth,estimate):
    if truth.shape!=estimate.shape or not np.isfinite(estimate).all():raise ValueError('Nonfinite/diverged or wrong-shaped estimate')
    mse=((estimate[2:]-truth[2:])**2).mean(0)
    return dict(rmse=float(np.sqrt(mse.sum())),rmse_coordinates=np.sqrt(mse).tolist(),samples=len(truth)-2)


def evaluate(data,output,only=None,factory=None,weights=None,candidate_name="IMMKN_candidate"):
    if bool(factory)!=bool(weights):raise ValueError("Candidate evaluation needs both --factory and --weights")
    data=Path(data);index=verify(data);output=Path(output);output.mkdir(parents=True,exist_ok=False);all_summary=[]
    for entry in index['entries']:
        if only and entry['family']!=only:continue
        folder=data/entry['folder'];p=json.loads((folder/'protocol.json').read_text());model=Model(p)
        Q,R=calibrate(model,load_records(folder,'train'));dest=output/entry['id'];dest.mkdir();dump(dest/'calibration.json',dict(q=Q.tolist(),r=R.tolist(),source='training split only',Q_includes='state/controlled-process residual second moments',R_includes='provided measurement residual second moments; no test tuning'))
        dump(dest/'protocol.json',p);rows=[];examples={};methods=METHODS+(['GPS_hold','wheel_IMU_dead_reckoning'] if p['family']=='nclt' else [])
        if factory:
            module,attribute=factory.split(':');spec=SimpleNamespace(process_model=model,f=model.f,h=model.h,q=Q,r=R,state_dim=model.d,observation_dim=model.m,parameters=model.hypotheses,transition=np.eye(3)*.97+np.ones((3,3))*.01,protocol=p)
            checkpoint=Path(str(weights).format(dataset=entry['id']))
            if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
            predict=getattr(importlib.import_module(module),attribute)(checkpoint,spec,'cpu');methods=[candidate_name]
        for record in load_records(folder,'test'):
            if p['family']=='nclt':
                finite=np.isfinite(record['observations']).all(-1);indices=np.flatnonzero(finite)
                if not len(indices):raise ValueError('No GPS initialization: '+record['date'])
                start=int(indices[0]);truth=record['truth'][start:][None];y=record['observations'][start:][None];controls=record['controls'][start:][None];ids=[record['date']]
            else:truth=record['truth'];y=record['observations'];controls=None;ids=list(range(len(y)));start=0
            for method in methods:
                if factory:
                    estimated=[]
                    for i,seq in enumerate(y):
                        try:
                            state=np.asarray(predict(seq.copy(),controls=None if controls is None else controls[i].copy()),float)
                            if state.shape!=(len(seq),model.d):raise ValueError('Candidate output must be (T,state_dim)')
                        except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError):state=np.full((len(seq),model.d),np.nan)
                        estimated.append(state)
                    est=np.stack(estimated);failures=np.where(np.isfinite(est).all(axis=(1,2)),-1,0)
                elif method=='GPS_hold':
                    est=np.zeros_like(y);est[:,0]=y[:,0]
                    for t in range(1,y.shape[1]):est[:,t]=np.where(np.isfinite(y[:,t]),y[:,t],est[:,t-1])
                    failures=np.full(len(y),-1)
                elif method=='wheel_IMU_dead_reckoning':
                    state,_=model.init(y[:,0],controls[:,0],np.broadcast_to(R,(len(y),model.m,model.m)));est=np.zeros((len(y),y.shape[1],model.d));est[:,0]=state
                    for t in range(1,y.shape[1]):est[:,t]=model.f(est[:,t-1],controls[:,t])[0]
                    failures=np.full(len(y),-1)
                else:est,_,failures=run(model,y,controls,Q,R,method,181000+(zlib.crc32(str(ids[0]).encode()) if p['family']=='nclt' else 0))
                if p['family']=='nclt':est=est[:,:,:2]
                for i,identifier in enumerate(ids):
                    try:metric=scores(truth[i],est[i]);failure=None
                    except ValueError as e:metric={};failure=str(e)
                    rows.append(dict(method=method,trajectory=identifier,metrics=metric,failure=failure,failure_step=int(failures[i]),skipped_source_prefix=start))
                if not examples or 'truth' not in examples:examples.update(truth=truth[0],observations=y[0])
                if method not in examples:examples[method]=est[0]
        summary={}
        for method in methods:
            selected=[r for r in rows if r['method']==method];valid=[r['metrics']['rmse'] for r in selected if r['failure'] is None];failed=sum(r['failure'] is not None for r in selected)
            value=float(np.mean(valid)) if valid else None;summary[method]=dict(mean_trajectory_rmse=value,failed=failed,trajectories=len(selected),units=p['units'])
            all_summary.append(dict(dataset=entry['id'],family=p['family'],method=method,mean_trajectory_rmse=value,failed=failed,trajectories=len(selected),units=p['units']))
        dump(dest/'evaluation.json',dict(summary=summary,rows=rows,scope='classical data-integration validation; no trained neural scores' if not factory else 'explicit user-provided candidate',factory=factory,weights=str(weights) if weights else None,mode_accuracy=None))
        np.savez_compressed(dest/'example.npz',**examples);(dest/'COMPLETE').write_text('All test trajectories attempted; inspect failure counts. No training.\n')
        print(entry['id'],summary,flush=True)
        dump(output/'summary.json',all_summary)
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_summary[0]),lineterminator='\n');w.writeheader();w.writerows(all_summary)
    (output/'COMPLETE').write_text('All requested dataset settings evaluated. No neural training.\n')


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);rows=json.loads((output/'summary.json').read_text());plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':9,'pdf.fonttype':42})
    colors=['#0F4C81','#CA933E','#8973A8','#C84B31']
    families=[f for f in ['lorenz','nl_ucm','nclt'] if any(r['family']==f for r in rows)];method_names=list(dict.fromkeys(r['method'] for r in rows if r['method'] not in ['GPS_hold','wheel_IMU_dead_reckoning']))
    fig,axes=plt.subplots(1,len(families),figsize=(4*len(families),3.6),layout='constrained');axes=np.atleast_1d(axes)
    for ax,family in zip(axes,families):
        settings=list(dict.fromkeys(r['dataset'] for r in rows if r['family']==family))
        if family!='nclt':settings.sort(key=lambda s:float(s.rsplit('_r',1)[1]))
        for color,method in zip(colors,method_names):
            values=[next(r['mean_trajectory_rmse'] for r in rows if r['dataset']==s and r['method']==method) for s in settings]
            if family=='nclt':ax.plot(range(len(settings)),values,'o-',lw=1.3,color=color,label=method.replace('_','-'));ax.set_xticks(range(len(settings)),settings)
            else:ax.plot([float(s.rsplit('_r',1)[1]) for s in settings],values,'o-',lw=1.3,color=color,label=method.replace('_','-'));ax.set_xscale('log')
        ax.set_title(family.upper());ax.set_xlabel('GPS input' if family=='nclt' else 'Provided measurement noise variance');ax.set_ylabel('Position RMSE / m' if family=='nclt' else 'State RMSE (dimensionless)');ax.grid(color='#E5E7EB',ls='--',lw=.6);ax.spines[['top','right']].set_visible(False)
        if family!='nclt':ax.set_yscale('log')
    axes[0].legend(frameon=False,fontsize=7)
    for ext in ['png','pdf']:fig.savefig(output/f'datasets_overview.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    if 'nclt' not in families:return
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for ax,version in zip(axes,['gps','rtk']):
        with np.load(output/f'nclt_{version}/example.npz') as z:
            ax.plot(*z['truth'].T,color='#2A9D8F',lw=1.8,label='Reference');ax.scatter(*z['observations'][::15].T,s=3,color='#9CA3AF',alpha=.4,label='GPS')
            for color,method in zip(colors,method_names):ax.plot(*z[method].T,lw=1,color=color,label=method.replace('_','-'))
        ax.set_aspect('equal',adjustable='datalim');ax.set(xlabel='North / m',ylabel='East / m',title='NCLT '+version.upper());ax.grid(color='#E5E7EB',ls='--',lw=.6)
    axes[0].legend(fontsize=6.5,frameon=False)
    for ext in ['png','pdf']:fig.savefig(output/f'nclt_trajectories.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['import','verify','evaluate','plot']);p.add_argument('--source',type=Path);p.add_argument('--data',type=Path,default=ROOT/'inputs/filternet_datasets_v1');p.add_argument('--output',type=Path,default=ROOT/'runs/filternet_datasets_classical');p.add_argument('--family',choices=['lorenz','nl_ucm','nclt']);p.add_argument('--factory');p.add_argument('--weights',type=str,help='Path template can contain {dataset}');p.add_argument('--name',default='IMMKN_candidate');a=p.parse_args()
    if a.action=='import':
        if a.source is None:p.error('--source required for one-time import')
        convert(a.source,a.data)
    elif a.action=='verify':verify(a.data)
    elif a.action=='evaluate':evaluate(a.data,a.output,a.family,a.factory,a.weights,a.name)
    else:plot(a.output)
if __name__=='__main__':main()

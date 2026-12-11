"""Generate/verify/evaluate/plot the supplementary Lorenz task. Never trains."""
import argparse,csv,hashlib,importlib,json
from pathlib import Path
import numpy as np
from .data import save_dataset,load_dataset,SPLIT_CODES
from .model import specification
from .classical import ekf,imm_ekf
ROOT=Path(__file__).resolve().parents[2]
CLASSICAL=['EKF_matched','IMM_EKF_calibrated','IMM_EKF_adaptive','IMM_EKF_mismatched']


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def verify(dataset):
    config,cal,parts=load_dataset(dataset);seen=set()
    for name,records in parts.items():
        x,y=records['truth'],records['observations']
        if x.shape!=y.shape or x.shape!=(config['counts'][name],config['steps'],3):raise ValueError('Invalid shape: '+name)
        if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite samples')
        for row in x:
            digest=hashlib.sha256(row.tobytes()).hexdigest()
            if digest in seen:raise ValueError('Repeated trajectory')
            seen.add(digest)
    print('Verified Lorenz:',{k:len(v['truth']) for k,v in parts.items()},'independent trajectories, no mode labels')
    return config,cal,parts


def metrics(truth,est,skip):
    if truth.shape!=est.shape or not np.isfinite(est).all():raise ValueError('Invalid state estimate')
    e=est[skip:]-truth[skip:];mse=(e*e).mean(axis=0)
    return dict(rmse_state_3d=float(np.sqrt(mse.sum())),rmse_coordinates=np.sqrt(mse).tolist(),
                mse_per_coordinate=float(mse.mean()),samples=len(e),units='dimensionless')


def evaluate(dataset,output,method='classical',weights=None,factory=None):
    config,cal,parts=verify(dataset);spec=specification(config,cal);y=parts['test']['observations'];truth=parts['test']['truth']
    output=Path(output)
    if output.exists():raise FileExistsError('Use a new output directory: '+str(output))
    rows=[];estimates={};methods=CLASSICAL if method=='classical' else [method]
    if method!='classical':
        if weights is None:raise ValueError('Neural/candidate evaluation requires trained --weights; no random-weight scores')
        if method=='candidate':
            if not factory:raise ValueError('Candidate requires --factory module:build')
            module,entry=factory.split(':');predict=getattr(importlib.import_module(module),entry)(weights,spec,'cpu')
        else:
            import torch
            from .neural import LorenzKalmanNet,LorenzSplitKalmanNet
            ck=torch.load(weights,map_location='cpu',weights_only=True)
            if ck.get('task')!=config['task'] or ck.get('method')!=method:raise ValueError('Requires a Lorenz-trained matching checkpoint, not previous linear-task weights')
            net={'knet':LorenzKalmanNet,'split':LorenzSplitKalmanNet}[method](config)
            net.load_state_dict(ck['state']);net.eval()
            def predict(sequence):
                with torch.no_grad():return net.rollout(torch.tensor(sequence[None],dtype=torch.float32))[0].numpy()
    for name in methods:
        if name=='EKF_matched':est,_=ekf(y,spec)
        elif name in CLASSICAL:est,_=imm_ekf(y,spec,adaptive=name.endswith('adaptive'),mismatched=name.endswith('mismatched'))
        else:est=np.stack([np.asarray(predict(seq.copy())) for seq in y])
        estimates[name]=est
        for i,(x,z) in enumerate(zip(truth,est)):
            try:r=metrics(x,z,config['skip_initial_samples']);failure=None
            except ValueError as e:r={};failure=str(e)
            rows.append(dict(method=name,trajectory=i,metrics=r,failure=failure))
    summary={}
    for name in methods:
        valid=[r['metrics']['rmse_state_3d'] for r in rows if r['method']==name and not r['failure']]
        failed=sum(r['method']==name and bool(r['failure']) for r in rows)
        summary[name]=dict(mean_trajectory_rmse_state_3d=float(np.mean(valid)) if valid else None,failed=failed,trajectories=len(y),units='dimensionless')
    output.mkdir(parents=True);write(output/'evaluation.json',dict(task=config['task'],status='extension integration check, not a neural comparison',summary=summary,rows=rows,
        neural_methods='not trained or ranked' if method=='classical' else 'explicit user-provided Lorenz checkpoint',
        initialization=config['initialization'],skip=config['skip_initial_samples'],mode_accuracy=None))
    write(output/'protocol.json',config);write(output/'calibration.json',cal)
    np.savez_compressed(output/'estimates.npz',truth=truth,observations=y,**estimates)
    with (output/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['method','mean_trajectory_rmse_state_3d','failed','trajectories','units'])
        for name,entry in summary.items():w.writerow([name,*entry.values()])
    (output/'COMPLETE').write_text('All requested estimates evaluated. No training was performed.\n')
    print(json.dumps(summary,indent=2))


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);data=np.load(output/'estimates.npz');report=json.loads((output/'evaluation.json').read_text());c=json.loads((output/'protocol.json').read_text())
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':9,'pdf.fonttype':42})
    fig=plt.figure(figsize=(10,3.8),layout='constrained');ax=fig.add_subplot(121,projection='3d');ts=fig.add_subplot(122)
    truth=data['truth'][0];obs=data['observations'][0];ax.plot(*truth.T,color='#0F4C81',lw=1.3,label='True state');ax.scatter(*obs[::5].T,color='#9CA3AF',alpha=.4,s=5,label='Noisy observation')
    ax.set(xlabel='x',ylabel='y',zlabel='z');ax.legend(fontsize=8)
    colors=['#6B7280','#CA933E','#8973A8','#C84B31']
    for color,name in zip(colors,report['summary']):
        e=np.linalg.norm(data[name]-data['truth'],axis=-1).mean(axis=0)
        t=np.arange(c['steps'])*c['dt'];ts.plot(t[c['skip_initial_samples']:],e[c['skip_initial_samples']:],lw=1.3,color=color,label=name.replace('_','-'))
    ts.set(xlabel='Model time',ylabel='Mean 3D state error (dimensionless)');ts.spines[['top','right']].set_visible(False);ts.grid(color='#E5E7EB',ls='--',lw=.6);ts.legend(fontsize=7.5,frameon=False)
    for ext in ['png','pdf']:fig.savefig(output/f'lorenz_overview.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['generate','verify','evaluate','plot','smoke']);p.add_argument('--config',type=Path,default=ROOT/'configs/lorenz.json');p.add_argument('--data',type=Path,default=ROOT/'inputs/lorenz_v1');p.add_argument('--output',type=Path,default=ROOT/'runs/lorenz_classical_smoke');p.add_argument('--method',choices=['classical','knet','split','candidate'],default='classical');p.add_argument('--weights',type=Path);p.add_argument('--factory');a=p.parse_args()
    if a.action in ['generate','smoke']:
        config=json.loads(a.config.read_text())
        if a.action=='generate' or not a.data.exists():save_dataset(config,a.data)
        elif json.loads((a.data/'protocol.json').read_text())!=config:raise ValueError('Existing dataset config differs; choose a new --data path')
    if a.action=='verify':verify(a.data)
    elif a.action in ['evaluate','smoke']:
        evaluate(a.data,a.output,a.method,a.weights,a.factory)
        if a.action=='smoke':plot(a.output)
    elif a.action=='plot':plot(a.output)
if __name__=='__main__':main()

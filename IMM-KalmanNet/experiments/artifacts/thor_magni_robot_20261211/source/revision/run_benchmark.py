"""Paired, causal re-evaluation of frozen IMM-KN weights.

Calibration/validation/test are disjoint trajectories. Runs are never overwritten.
This evaluates corrected inference, not newly trained or stateful GRU weights.
"""
import argparse,csv,hashlib,json,sys,time
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from revision.consistent_imm import Spec,LegacyNets,filter_imm,spd
from revision.metrics import trajectory_metrics
import cvct_core as cc


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def load_legacy(kind):
    directory=ROOT/('model' if kind=='rml' else 'model_cvct' if kind=='cvct' else 'model_mj_planar_trained')
    if kind!='rml':nets,scales=cc.load_nets(str(directory),2 if kind=='cvct' else 4)
    else:
        def load(n):
            net=torch.load(directory/n,map_location='cpu',weights_only=False);net.eval();return net
        nets=dict(Q=load('Qmodel.pkl'),P=[load(f'Pmodel{i}.pkl') for i in range(1,6)],S=[load(f'Smodel{i}.pkl') for i in range(1,6)],mu=load('mumodel.pkl'))
        scales=dict(Q=1e-4,P=[.01]*5,S=[.01]*5,mu=.1)
    return LegacyNets(nets,scales),{str(p.relative_to(ROOT)):digest(p) for p in directory.glob('*.pkl')}


def read_robot(path):
    with np.load(path) as d:
        result=[]
        for i in range(len(d['base_x'])):
            dt=float(np.median(np.diff(d['t'][i])));stride=round(.1/dt)
            xy=np.c_[d['base_x'][i,::stride],d['base_y'][i,::stride]]
            velocity=np.vstack([np.zeros(2),np.diff(xy,axis=0)/.1])
            x=np.c_[xy[:,0],velocity[:,0],xy[:,1],velocity[:,1]]
            result.append(dict(id=i,x=x,mode=np.array([3,0,1,2])[d['seg'][i,::stride].astype(int)]))
        return result


def dataset(kind,path,cases,family="legacy",test_start=None):
    if kind=="thor_magni_robot":
        from thor_magni_robot.dataset import load_dataset
        return load_dataset(path)
    if kind=="thor":
        from thor.dataset import load_dataset
        return load_dataset(path)
    if kind=='cvct':
        a,h=cc.make_models();a=np.array(a);h=h[0];p=np.array([[.9,.1],[.1,.9]])
        def make(seed):
            x,_,mode,*_=cc.gen_switching_traj(a,[h,h],2500,np.random.default_rng(seed));return dict(id=seed,x=x.T,mode=mode)
        train=[make(40000+i) for i in range(20)];val=[make(50000+i) for i in range(8)];test=[make((60000 if test_start is None else test_start)+i) for i in range(cases)]
        spec=Spec(a,h,p,np.eye(4)*.5,np.eye(2)*150.,(0,2),'cvct')
        return spec,train,val,test,dict(source='generated CV/CT',train_seeds=[40000,40019],validation_seeds=[50000,50007],test_seed_start=(60000 if test_start is None else test_start))
    if kind=='mujoco':
        import window_imm as wi
        a,h,p=wi.models();train=read_robot(path/'planar_train.npz');val=read_robot(path/'planar_validation.npz');test=read_robot(path/'planar_test.npz')[:cases]
        spec=Spec(a,h,p,np.eye(4)*.001,np.eye(2)*.02**2,(0,2),'mujoco')
        return spec,train,val,test,dict(source='MuJoCo',mode_labels='command categories, not instantaneous dynamics',data_sha256={p.name:digest(p) for p in path.glob('*.npz')})
    import pandas as pd
    import reproduce_paper as historical
    d=pd.read_csv(path)
    def read(ids):
        records=[]
        for vid in ids:
            f=d[d.vehicleID==vid];v=f.iloc[:,4:8].to_numpy(float);latent=np.r_[0,np.diff(v[:,3])]
            if len(v)>10:records.append(dict(id=int(vid),x=np.c_[v,latent],mode=None))
        return records
    a=np.array([getattr(historical,f'A{i}') for i in range(1,6)]);h=historical.C1
    if family=='physical_heading':
        # Fixed small-heading hypotheses in SI-compatible kinematics, declared before evaluation.
        # Speed is supplied in km/h and acceleration in m/s^2, as in the CSV.
        headings=np.array([0.,.05,-.05,.1,-.1]);a=np.tile(np.eye(5),(5,1,1))
        for j,heading in enumerate(headings):
            a[j,0,2]=np.sin(heading)/30/3.6;a[j,1,2]=np.cos(heading)/30/3.6
            a[j,2,3]=3.6/30;a[j,3,4]=1.
    spec=Spec(a,h,np.eye(5)*.95+np.ones((5,5))*.01,np.eye(5)*.001,np.eye(4)*.05,(0,1),'rml')
    return spec,read(range(101,131)),read(range(51,63)),read(range(1 if test_start is None else test_start,(1 if test_start is None else test_start)+cases)),dict(source='RML7',model_family=family,heading_radians=([0.,.05,-.05,.1,-.1] if family=='physical_heading' else None),data_sha256=digest(path),calibration_ids=[101,130],validation_ids=[51,62],test_ids=[1 if test_start is None else test_start,(1 if test_start is None else test_start)+cases-1],dt=1/30,observations=list(d.columns[4:8]),latent='previous acceleration difference used as offline reference only; never injected at inference')


def reference_residuals(record,spec):
    x=record['x'];errors=x[1:,None,:]-np.einsum('jab,tb->tja',spec.a,x[:-1])
    if record['mode'] is None:
        modes=np.argmin(np.sum((errors/(np.std(x,axis=0)+1e-3))**2,axis=2),axis=1)
    else:
        # Synthetic X[k] is generated by mode[k], not mode[k-1]. Robot command
        # labels describe the preceding integration interval and remain approximate.
        modes=record['mode'][1:] if spec.name=='cvct' else record['mode'][:-1]
    return errors[np.arange(len(errors)),modes],modes


def calibration(spec,train):
    covs=[];counts=np.ones((len(spec.a),len(spec.a)))*.1
    for rec in train:
        residual,modes=reference_residuals(rec,spec);covs.append(spd(np.cov(residual.T)))
        for i,j in zip(modes[:-1],modes[1:]):counts[i,j]+=1
    q=spd(np.median(covs,axis=0));p=counts/counts.sum(1,keepdims=True)
    return replace(spec,q=q,transition=p)


def observation(rec,spec,seed):
    rng=np.random.default_rng(seed)
    factor=rng.uniform(0,2) if spec.name=='rml' else rng.uniform(100/150,200/150) if spec.name=='cvct' else 1.
    y=rec['x']@spec.h.T+rng.multivariate_normal(np.zeros(spec.h.shape[0]),spec.r*factor,size=len(rec['x']))
    return y


def tune(spec,val,out):
    scores=[];n=len(spec.a)
    # Predeclared grid, validation trajectories only. No test-based selection.
    for factor in [.1,1.,10.]:
        for stay in [.8,.95,.995]:
            p=np.full((n,n),(1-stay)/(n-1));np.fill_diagonal(p,stay)
            candidate=replace(spec,q=spec.q*factor,transition=p);values=[]
            for i,record in enumerate(val):
                short=dict(record,x=record['x'][:600]);y=observation(short,spec,71000+i)
                try:
                    estimate,*_=filter_imm(y,candidate)
                    values.append(trajectory_metrics(short['x'][:,spec.position],estimate[:,spec.position],2)['rmse_position_m'])
                except (FloatingPointError,np.linalg.LinAlgError):values.append(float('inf'))
            score=float(np.mean(values));scores.append(dict(q_multiplier=factor,stay_probability=stay,score_m=score))
    best=min(scores,key=lambda r:r['score_m']);p=np.full((n,n),(1-best['stay_probability'])/(n-1));np.fill_diagonal(p,best['stay_probability'])
    (out/'validation_selection.json').write_text(json.dumps(dict(grid=scores,selected=best),indent=2));print('Validation selected:',best,flush=True)
    return replace(spec,q=spec.q*best['q_multiplier'],transition=p)


def aggregate(rows):
    result={}
    for name in sorted(set(r['method'] for r in rows)):
        group=[r for r in rows if r['method']==name];ok=[r for r in group if not r['failed']]
        # Average replicates within trajectory before bootstrapping independent trajectories.
        ids=sorted(set(r['trajectory'] for r in ok));values=np.array([np.mean([r['rmse_position_m'] for r in ok if r['trajectory']==i]) for i in ids])
        ci=np.percentile(np.random.default_rng(0).choice(values,(2000,len(values)),replace=True).mean(1),[2.5,97.5]).tolist() if len(values) else None
        result[name]=dict(runs=len(group),failed=len(group)-len(ok),independent_trajectories=len(ids),mean_rmse_position_m=float(values.mean()) if len(values) else None,trajectory_bootstrap_ci95_m=ci)
        for key in ['rmse_x_m','rmse_y_m','mode_accuracy','balanced_mode_accuracy','coverage95','milliseconds_per_step','mode_brier','switch_miss_fraction']:
            entries=[r[key] for r in ok if key in r]
            if entries:result[name]['mean_'+key]=float(np.mean(entries))
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['rml','cvct','mujoco'],required=True);ap.add_argument('--data',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cases',type=int,default=50);ap.add_argument('--noise-trials',type=int,default=1);ap.add_argument('--checkpoint',type=Path);ap.add_argument('--frame-checkpoint',type=Path);ap.add_argument('--family',choices=['legacy','physical_heading'],default='legacy');ap.add_argument('--methods',help='Comma-separated method subset');ap.add_argument('--test-start',type=int);args=ap.parse_args()
    if args.cases<1 or args.noise_trials<1 or (args.dataset=='rml' and args.cases>50):ap.error('Invalid counts or RML test/validation split overlap')
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    spec,train,val,test,source=dataset(args.dataset,args.data,args.cases,args.family,args.test_start)
    if args.checkpoint:
        from revision.train_causal import Predictor
        bundle=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if bundle['protocol']['family']!=args.family:raise ValueError('Checkpoint model-family mismatch')
        nets=Predictor(bundle);weights={str(args.checkpoint):digest(args.checkpoint)}
        frame=Predictor(torch.load(args.frame_checkpoint,map_location='cpu',weights_only=False)) if args.frame_checkpoint else None
    else:nets,weights=load_legacy(args.dataset);frame=None
    spec=tune(calibration(spec,train),val,args.output)
    protocol=dict(dataset=args.dataset,source=source,weights_sha256=weights,initialization='first two noisy observations, zero unobserved state; no true-state initialization',inference=('strictly causal trained Q/P/S windows' if args.checkpoint else 'strictly causal frozen single-frame Q/P/S networks')+'; projected joint probability; effective R projection',uncertainty='Gaussian surrogate moment diagnostics; no safety/calibration guarantee',q=spec.q.tolist(),r_nominal=spec.r.tolist(),transition=spec.transition.tolist(),noise_seed=81000,noise_trials=args.noise_trials,test_trajectories=len(test),training=(bundle['protocol'] if args.checkpoint else 'frozen legacy artifacts; no new optimization; source experiment does not provide training-data hashes'),a=spec.a.tolist(),h=spec.h.tolist(),source_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    protocol['training_seed']=(bundle['protocol']['seed'] if args.checkpoint else None)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2));rows=[];examples={}
    methods=['Origin','IMM_calibrated','IMM_adaptive','IMM_mismatch','IMM_prob_only','IMM_cov_only','IMM_KN']+(['IMM_frame'] if frame is not None else [])
    if args.methods:
        requested=args.methods.split(',')
        if not set(requested)<=set(methods):ap.error('Unknown/unavailable method')
        methods=requested
    for ti,record in enumerate(test):
        for mc in range(args.noise_trials):
            seed=81000+100*ti+mc;y=observation(record,spec,seed);rng=np.random.default_rng(seed+100000)
            mismatch=replace(spec,q=spec.q*10**rng.uniform(-1,1),r=spec.r*10**rng.uniform(-1,1),transition=rng.dirichlet(np.ones(len(spec.a)),size=len(spec.a)))
            for name in methods:
                start=time.perf_counter();base=dict(method=name,trajectory=record['id'],noise_trial=mc,failed=False)
                try:
                    if name=='Origin':estimate=y@np.linalg.pinv(spec.h).T;u=None;cov=None;diagnostic={}
                    else:
                        estimate,u,cov,diagnostic=filter_imm(y,mismatch if name=='IMM_mismatch' else spec,frame if name=='IMM_frame' else nets,learn_mix=name in ['IMM_prob_only','IMM_KN','IMM_frame'],learn_cov=name in ['IMM_cov_only','IMM_KN','IMM_frame'],adaptive=name=='IMM_adaptive')
                    metrics=trajectory_metrics(record['x'][:,spec.position],estimate[:,spec.position],2)
                    if metrics['peak_position_error_m']>1000:raise FloatingPointError('Divergence threshold 1000 m')
                    base.update(metrics,milliseconds_per_step=(time.perf_counter()-start)*1000/(len(y)-2),diagnostics=diagnostic)
                    if u is not None:
                        if record['mode'] is not None:
                            truth=record['mode'][2:];pred=u[2:].argmax(1);base['mode_accuracy']=float(np.mean(pred==truth));base['balanced_mode_accuracy']=float(np.mean([np.mean(pred[truth==j]==j) for j in np.unique(truth)]))
                            onehot=np.eye(len(spec.a))[truth]
                            base['mode_brier']=float(np.mean(np.sum((u[2:]-onehot)**2,axis=1)))
                            changes=np.flatnonzero(np.diff(record['mode'])!=0)+1;delays=[];miss=0
                            for ci,at in enumerate(changes):
                                end=changes[ci+1] if ci+1<len(changes) else len(u)
                                found=next((z for z in range(max(at,2),end-2) if np.all(u[z:z+3].argmax(1)==record['mode'][at])),None)
                                if found is None:miss+=1
                                else:delays.append((found-at)*(1. if spec.name=='cvct' else .1))
                            base['switch_delay_mean_s']=float(np.mean(delays)) if delays else None
                            base['switch_miss_fraction']=miss/max(len(changes),1)
                            base['mode_confusion']=[[int(np.sum((truth==i)&(pred==j))) for j in range(len(spec.a))] for i in range(len(spec.a))]
                        pos=list(spec.position);pc=cov[2:][:,pos][:,:,pos];error=estimate[2:,pos]-record['x'][2:,pos]
                        nees=np.einsum('ti,ti->t',error,np.linalg.solve(pc,error[:,:,None])[:,:,0]);base['coverage95']=float(np.mean(nees<=5.991464547))
                    if ti==0 and mc==0:
                        examples[name]=estimate
                        if u is not None:examples[name+'_probabilities']=u
                        if cov is not None:examples[name+'_covariance']=cov
                except (FloatingPointError,np.linalg.LinAlgError,OverflowError,ValueError) as e:base.update(failed=True,error=str(e))
                rows.append(base)
            (args.output/'evaluation.json').write_text(json.dumps(dict(summary=aggregate(rows),runs=rows),indent=2))
            print(f'{args.dataset}: {ti+1}/{len(test)} trajectory, noise {mc+1}/{args.noise_trials}',flush=True)
    np.savez_compressed(args.output/'example.npz',truth=test[0]['x'],observation=observation(test[0],spec,81000),**examples)
    print(json.dumps(aggregate(rows),indent=2),flush=True)
if __name__=='__main__':main()

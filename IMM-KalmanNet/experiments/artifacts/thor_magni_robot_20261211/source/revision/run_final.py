"""Execute frozen holdouts; learned recursion is evaluated one trajectory at a time."""
import argparse,json,time,sys,platform
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from revision.run_benchmark import dataset,calibration,tune,observation,digest,aggregate
from revision.metrics import trajectory_metrics
from revision.batched import filter_batch
from revision.train_causal import Predictor
from revision.consistent_imm import filter_imm


def score(record,y,estimate,u,cov,diagnostic,spec,name,mc,seed):
    row=dict(method=name,trajectory=record['id'],noise_trial=mc,training_seed=seed,failed=False)
    try:
        row.update(trajectory_metrics(record['x'][:,spec.position],estimate[:,spec.position],2),diagnostics=diagnostic)
        if row['peak_position_error_m']>1000:raise FloatingPointError('Diverged beyond 1000 m')
        if u is not None:
            pos=list(spec.position);error=estimate[2:,pos]-record['x'][2:,pos];pc=cov[2:][:,pos][:,:,pos]
            nees=np.einsum('ti,ti->t',error,np.linalg.solve(pc,error[:,:,None])[:,:,0]);row['coverage95']=float(np.mean(nees<=5.991464547))
            if record['mode'] is not None:
                truth=record['mode'][2:];pred=u[2:].argmax(1);n=len(spec.a)
                row.update(mode_accuracy=float(np.mean(pred==truth)),balanced_mode_accuracy=float(np.mean([np.mean(pred[truth==j]==j) for j in np.unique(truth)])),mode_brier=float(np.mean(np.sum((u[2:]-np.eye(n)[truth])**2,axis=1))))
                row['mode_confusion']=[[int(np.sum((truth==i)&(pred==j))) for j in range(n)] for i in range(n)]
                changes=np.flatnonzero(np.diff(record['mode'])!=0)+1;delay=[];miss=0
                for ci,at in enumerate(changes):
                    end=changes[ci+1] if ci+1<len(changes) else len(u)
                    found=next((j for j in range(max(at,2),end-2) if np.all(u[j:j+3].argmax(1)==record['mode'][at])),None)
                    if found is None:miss+=1
                    else:delay.append((found-at)*(1. if spec.name=='cvct' else .1))
                row['switch_delay_mean_s']=float(np.mean(delay)) if delay else None;row['switch_miss_fraction']=miss/max(len(changes),1)
    except (FloatingPointError,np.linalg.LinAlgError,ValueError) as e:row.update(failed=True,error=str(e))
    return row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['rml','cvct','mujoco'],required=True);ap.add_argument('--data',type=Path);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--frame-checkpoint',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',choices=['cpu'],default='cpu',help='Authoritative learned evaluation uses CPU scalar recursion');a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    family='physical_heading' if a.dataset=='rml' else 'legacy';start=201 if a.dataset=='rml' else 70000 if a.dataset=='cvct' else None
    count=30 if a.dataset=='mujoco' else 50;trials=3 if a.dataset=='mujoco' else 1
    spec,train,val,test,source=dataset(a.dataset,a.data,count,family,start)
    spec=tune(calibration(spec,train),val,a.output)
    bundle=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if bundle['protocol']['family']!=family:raise ValueError('Checkpoint family does not match protocol')
    nets=Predictor(bundle);seed=bundle['protocol']['seed'];frame=None
    if a.frame_checkpoint:frame=Predictor(torch.load(a.frame_checkpoint,map_location='cpu',weights_only=False))
    protocol=dict(dataset=a.dataset,source=source,training_seed=seed,training=bundle['protocol'],weight_sha256=digest(a.checkpoint),frame_weight_sha256=digest(a.frame_checkpoint) if frame else None,initialization='two noisy observations; zero unobserved states; exclude two samples',execution='CPU scalar learned recursion, analytical baselines batched and independently checked; not online latency measurement',device='cpu',device_name=platform.processor(),test_trajectories=len(test),noise_trials=trials,noise_seed=81000,q=spec.q.tolist(),r=spec.r.tolist(),transition=spec.transition.tolist(),a=spec.a.tolist(),h=spec.h.tolist(),source_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2));records=[];ys=[];mc_ids=[];mismatches=[]
    for ti,rec in enumerate(test):
        for mc in range(trials):
            records.append(rec);ys.append(observation(rec,spec,81000+100*ti+mc));mc_ids.append(mc);rng=np.random.default_rng(181000+100*ti+mc)
            mismatches.append(dict(q=spec.q*10**rng.uniform(-1,1),r=spec.r*10**rng.uniform(-1,1),transition=rng.dirichlet(np.ones(len(spec.a)),size=len(spec.a))))
    methods=['Origin','IMM_calibrated','IMM_adaptive','IMM_mismatch','IMM_prob_only','IMM_cov_only','IMM_KN','IMM_frame'] if frame else ['IMM_KN']
    rows=[];examples={'truth':test[0]['x'],'observation':ys[0]};timing={}
    if test[0]['mode'] is not None:examples['mode']=test[0]['mode']
    for name in methods:
        began=time.perf_counter();print(a.dataset,seed,'begin',name,flush=True)
        if name=='Origin':
            for rec,y,mc in zip(records,ys,mc_ids):rows.append(score(rec,y,y@np.linalg.pinv(spec.h).T,None,None,{},spec,name,mc,None))
            examples[name]=ys[0]@np.linalg.pinv(spec.h).T
        elif name in ['IMM_prob_only','IMM_cov_only','IMM_KN','IMM_frame']:
            for i,(rec,y,mc) in enumerate(zip(records,ys,mc_ids)):
                try:
                    est,pro,co,di=filter_imm(y,spec,frame if name=='IMM_frame' else nets,learn_mix=name in ['IMM_prob_only','IMM_KN','IMM_frame'],learn_cov=name in ['IMM_cov_only','IMM_KN','IMM_frame'])
                    rows.append(score(rec,y,est,pro,co,di,spec,name,mc,seed))
                    if i==0:examples[name]=est;examples[name+'_probabilities']=pro;examples[name+'_covariance']=co
                except (FloatingPointError,np.linalg.LinAlgError,ValueError) as e:
                    rows.append(dict(method=name,trajectory=rec['id'],noise_trial=mc,training_seed=seed,failed=True,error=str(e)))
                if (i+1)%10==0:print(a.dataset,seed,name,'trajectory',i+1,'/',len(records),flush=True)
        else:
            override={key:np.stack([d[key] for d in mismatches]) for key in ['q','r','transition']} if name=='IMM_mismatch' else None
            try:
                estimates,probabilities,covs,diagnostic=filter_batch(ys,spec,frame if name=='IMM_frame' else nets,learn_mix=name in ['IMM_prob_only','IMM_KN','IMM_frame'],learn_cov=name in ['IMM_cov_only','IMM_KN','IMM_frame'],adaptive=name=='IMM_adaptive',overrides=override)
                for i,(rec,y,mc) in enumerate(zip(records,ys,mc_ids)):
                    length=len(y);rows.append(score(rec,y,estimates[i,:length],probabilities[i,:length],covs[i,:length],diagnostic[i],spec,name,mc,seed if name.startswith('IMM_') and name not in ['IMM_calibrated','IMM_adaptive','IMM_mismatch'] else None))
                examples[name]=estimates[0,:len(ys[0])];examples[name+'_probabilities']=probabilities[0,:len(ys[0])];examples[name+'_covariance']=covs[0,:len(ys[0])]
            except (FloatingPointError,np.linalg.LinAlgError,ValueError) as e:
                rows.extend(dict(method=name,trajectory=r['id'],noise_trial=mc,training_seed=seed,failed=True,error=str(e)) for r,mc in zip(records,mc_ids))
        timing[name]=time.perf_counter()-began
        (a.output/'evaluation.json').write_text(json.dumps(dict(summary=aggregate(rows),runs=rows,batch_seconds=timing),indent=2))
        np.savez_compressed(a.output/'example.npz',**examples)
        print(a.dataset,seed,'end',name,'seconds',timing[name],flush=True)
    (a.output/'COMPLETE').write_text('All planned methods evaluated; inspect failure counts in evaluation.json\n')
if __name__=='__main__':main()

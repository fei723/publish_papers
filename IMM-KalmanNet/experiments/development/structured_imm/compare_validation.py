"""Compare all currently available CV/CT development checkpoints on validation only.

Re-evaluates classical/legacy checkpoints on full validation sequences and official
KalmanNet on CPU FP32 scalar trajectories. It neither trains nor loads test data.
Outputs are snapshots; incomplete structured runs never enter final seed means.
"""
import argparse,csv,hashlib,json,time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from common import HERE,SUITE,RUN,CACHE,dump
from adapters.official import KalmanNet
from revision.batched import filter_batch,BatchPredictor


def metrics(est,cache):
    finite=bool(np.isfinite(est).all());rows=[];pos=list(cache['spec'].position)
    if not finite:raise FloatingPointError('Nonfinite validation output; do not silently omit trajectories')
    for i,r in enumerate(cache['validation']):
        row=dict(trajectory=i)
        for length in [600,2500]:
            err=est[i,2:length,pos].T-r['x'][2:length,pos]
            row[f'rmse_{length}_m']=float(np.sqrt(np.mean(np.sum(err**2,axis=1))))
        rows.append(row)
    return dict(mean_rmse_600_m=float(np.mean([r['rmse_600_m'] for r in rows])),
        mean_rmse_2500_m=float(np.mean([r['rmse_2500_m'] for r in rows])),finite=finite,rows=rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'reports/all_method_validation_20261211');a=p.parse_args()
    torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=True);cache=torch.load(CACHE,map_location='cpu',weights_only=False);spec=cache['spec'];ys=[r['y'] for r in cache['validation']];started=time.time()
    rows=[];old=SUITE/'runs/exp1_cvct_development_20261211';oldvals=json.loads((old/'validation_original.json').read_text())['rows']
    def persist(row):
        rows.append(row);dump(a.output/'summary.json',dict(scope='development validation; not matched-budget paper ranking',test_evaluated=False,cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest(),rows=rows,seconds=time.time()-started));print({k:v for k,v in row.items() if k!='rows'},flush=True)
    for method in ['Calibrated_IMM','Adaptive_IMM','Mismatched_IMM']:
        path=a.output/f'{method}.json'
        if path.exists():result=json.loads(path.read_text())
        else:
            overrides=None
            if method=='Mismatched_IMM':
                # Same declared perturbation family as run_classical.py. Distinct
                # validation seeds, not test draw seeds, avoid reusing test settings.
                rngs=[np.random.default_rng(331000+i) for i in range(len(ys))]
                miss=[dict(q=spec.q*10**g.uniform(-1,1),r=spec.r*10**g.uniform(-1,1),transition=g.dirichlet(np.ones(len(spec.a)),size=len(spec.a))) for g in rngs]
                overrides={k:np.stack([m[k] for m in miss]) for k in ['q','r','transition']}
            est,_,_,_=filter_batch(ys,spec,adaptive=method=='Adaptive_IMM',overrides=overrides);result=metrics(est,cache)
            result.update(method=method,seed=None,execution='CPU numpy float64 independent trajectories batched',mismatch_seed_start=331000 if overrides else None)
            dump(path,result)
        persist(result)
    for seed in [17,29,41]:
        for method in ['Mixing_only','Cov_only','Full_window10','Full_frame1']:
            path=a.output/f'{method}_seed{seed}.json'
            if path.exists():result=json.loads(path.read_text())
            else:
                w=1 if method=='Full_frame1' else 10;ckpath=old/f'original_window{w}_seed{seed}/weights.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False)
                pred=BatchPredictor(ck,device='cpu');est,_,_,_=filter_batch(ys,spec,pred,learn_mix=method in ['Mixing_only','Full_window10','Full_frame1'],learn_cov=method!='Mixing_only')
                result=metrics(est,cache);expected=next(r['validation_rmse_m'] for r in oldvals if r['seed']==seed and r['method']==method)
                delta=abs(result['mean_rmse_600_m']-expected)
                if delta>.001:raise AssertionError(f'Prefix disagrees with old scalar validation: {method}/{seed} {delta}')
                result.update(method=method,seed=seed,checkpoint_sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest(),execution='CPU numpy double + torch FP32 batched independent trajectories',prefix_difference_from_original_scalar_m=delta)
                dump(path,result)
            persist(result)
    for seed in [17,29,41]:
        path=a.output/f'KalmanNet_seed{seed}.json'
        if path.exists():result=json.loads(path.read_text())
        else:
            ckpath=SUITE/f'runs/exp1_cvct_development_v2_20261211/knet_seed{seed}/weights.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=False);net=KalmanNet(ck['A'],ck['H']);net.load_state_dict(ck['state']);net.eval();estimates=[]
            with torch.inference_mode():
                for record in cache['validation']:
                    y=record['y'][None];offset=np.zeros((1,1,spec.h.shape[1]));pos=list(spec.position);offset[:,:,pos]=(y[:,:1]@np.linalg.pinv(spec.h).T)[:,:,pos]
                    yn=(y-offset@spec.h.T)/ck['observation_scale'];est=net.rollout(torch.tensor(yn,dtype=torch.float32)).numpy()[0]*ck['state_scale']+offset[0];estimates.append(est)
            result=metrics(np.stack(estimates),cache);result.update(method='KalmanNet',seed=seed,checkpoint_sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest(),selected_step=ck['selected_step'],execution='CPU FP32 scalar trajectory')
            if abs(result['mean_rmse_600_m']-ck['validation_rmse_m'])>.001:raise AssertionError('KalmanNet CPU/GPU prefix mismatch')
            dump(path,result)
        persist(result)
    split=json.loads((SUITE/'runs/exp1_cvct_split_fullstate_v3_20261211/full_validation_verification.json').read_text())
    for r in split['rows']:
        persist(dict(method='Split_KalmanNet',seed=r['seed'],mean_rmse_600_m=r['mean_rmse_first600_m'],mean_rmse_2500_m=r['mean_rmse_full_m'],finite=r['status']=='validation_finite',checkpoint_sha256=r['checkpoint_sha256'],rows=r['trajectories'],execution='existing CPU FP32 scalar full verification'))
    for method in ['joint','noise','transition']:
        for seed in [17,29,41]:
            folder=RUN/f'{method}_seed{seed}'
            if not (folder/'COMPLETE').exists() or not (folder/'VALIDATED').exists():continue
            v=json.loads((folder/'full_validation.json').read_text());persist(dict(method='Structured_'+method,seed=seed,**{k:v[k] for k in ['mean_rmse_600_m','mean_rmse_2500_m','finite','rows','selected_step']},execution='CPU FP64 full validation of completed training checkpoint'))
    with (a.output/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['method','seed','mean_rmse_600_m','mean_rmse_2500_m','finite','execution'],extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
    (a.output/'COMPLETE').write_text('All available methods evaluated; incomplete structured jobs excluded. Snapshot, not a final paper ranking.\n')


if __name__=='__main__':main()

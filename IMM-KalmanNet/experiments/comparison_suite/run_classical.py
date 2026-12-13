"""Rerun the three fixed traditional IMM controls on identical observations."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from common import ROOT,BASE,load,observation
from highd_data import load_highd,observation_highd
from revision.batched import filter_batch
from revision.run_final import score

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['cvct','rml','mujoco','highd']);p.add_argument('--output-root',type=Path,default=ROOT/'runs/selected/classical');a=p.parse_args();torch.set_num_threads(1);spec,_,_,test,_=load_highd(BASE) if a.dataset=='highd' else load(a.dataset,BASE);out=a.output_root/a.dataset
    obs=observation_highd if a.dataset=='highd' else observation
    if (out/'COMPLETE').exists():print(a.dataset,'already complete');return
    out.mkdir(parents=True,exist_ok=False);records=[];ys=[];trials=[];miss=[]
    for i,r in enumerate(test):
        for trial in range(3 if a.dataset=='mujoco' else 1):
            records.append(r);trials.append(trial);ys.append(obs(r,spec,81000+100*i+trial));rng=np.random.default_rng(181000+100*i+trial);miss.append(dict(q=spec.q*10**rng.uniform(-1,1),r=spec.r*10**rng.uniform(-1,1),transition=rng.dirichlet(np.ones(len(spec.a)),size=len(spec.a))))
    rows=[];examples={'truth':test[0]['x'],'observation':ys[0]};timing={}
    for method in ['IMM_calibrated','IMM_adaptive','IMM_mismatch']:
        start=time.perf_counter();override={key:np.stack([m[key] for m in miss]) for key in ['q','r','transition']} if method=='IMM_mismatch' else None
        estimates,prob,cov,di=filter_batch(ys,spec,adaptive=method=='IMM_adaptive',overrides=override)
        for i,(r,y,trial) in enumerate(zip(records,ys,trials)):
            T=len(y);rows.append(score(r,y,estimates[i,:T],prob[i,:T],cov[i,:T],di[i],spec,method,trial,None))
        examples[method]=estimates[0,:len(ys[0])];timing[method]=time.perf_counter()-start
    (out/'evaluation.json').write_text(json.dumps(dict(runs=rows,seconds=timing),indent=2)+'\n');np.savez_compressed(out/'example.npz',**examples);(out/'COMPLETE').write_text('Three traditional IMM controls evaluated.\n');print(a.dataset,timing)
if __name__=='__main__':main()

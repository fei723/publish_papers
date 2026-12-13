"""Common candidate test entry: factory(checkpoint, spec, device)->predict(y)."""
import argparse,importlib,json,time
from pathlib import Path
import numpy as np
import torch
from common import ROOT,BASE,load,observation,trajectory_metrics
from highd_data import load_highd,observation_highd

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['cvct','rml','mujoco','highd']);p.add_argument('--factory',default='candidates.joint_qr.adapter:build');p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--name',default='IMMKN_candidate');p.add_argument('--limit',type=int,help='Smoke only; never mix limited results into full benchmark');a=p.parse_args();torch.set_num_threads(1);spec,_,_,test,_=load_highd(BASE) if a.dataset=='highd' else load(a.dataset,BASE);module,entry=a.factory.split(':');predict=getattr(importlib.import_module(module),entry)(a.checkpoint,spec,'cpu');a.output.mkdir(parents=True,exist_ok=False);rows=[];started=time.time();examples={}
    obs=observation_highd if a.dataset=='highd' else observation
    for i,r in enumerate(test[:a.limit] if a.limit else test):
        for trial in range(3 if a.dataset=='mujoco' else 1):
            y=obs(r,spec,81000+100*i+trial)
            try:
                estimate=np.asarray(predict(y.copy()),dtype=float)
                if estimate.shape!=r['x'].shape:raise ValueError('Predictor must return (time,state_dimension)')
                metrics=trajectory_metrics(r['x'][:,spec.position],estimate[:,spec.position],2);failure=None
                if i==0 and trial==0:examples=dict(truth=r['x'],observations=y,estimate=estimate,position=np.array(spec.position))
            except (ValueError,FloatingPointError,RuntimeError,np.linalg.LinAlgError) as e:metrics={};failure=str(e)
            rows.append(dict(trajectory_index=i,trial=trial,metrics=metrics,failure=failure))
    np.savez_compressed(a.output/'example.npz',**examples);(a.output/'evaluation.json').write_text(json.dumps(dict(method=a.name,dataset=a.dataset,factory=a.factory,checkpoint=str(a.checkpoint),smoke_only=bool(a.limit),rows=rows,seconds=time.time()-started),indent=2)+'\n');print(a.name,a.dataset,'trials',len(rows),'failures',sum(r['failure'] is not None for r in rows))
if __name__=='__main__':main()

"""Strict scalar held-out inference; test sigma is not given to any filter."""
import argparse,json,sys,time,hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from thor.dataset import load_dataset
from revision.consistent_imm import filter_imm
from revision.train_causal import Predictor
from revision.metrics import trajectory_metrics


def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--frame',type=Path);p.add_argument('--sigma',type=float,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=False)
 spec,_,_,test,source=load_dataset(a.data);cal=json.loads(a.calibration.read_text());spec=replace(spec,q=np.array(cal['q']),r=np.array(cal['r']),transition=np.array(cal['transition']))
 bundle=torch.load(a.checkpoint,map_location='cpu',weights_only=False);seed=bundle['protocol']['seed'];nets=Predictor(bundle);frame=Predictor(torch.load(a.frame,map_location='cpu',weights_only=False)) if a.frame else None
 methods=['Origin','IMM_calibrated','IMM_adaptive','IMM_prob_only','IMM_cov_only','IMM_KN','IMM_frame'] if seed==17 else ['IMM_prob_only','IMM_KN']
 if 'IMM_frame' in methods and frame is None:raise ValueError('Missing frame checkpoint')
 protocol=dict(dataset=source,calibration=cal,training_seed=seed,sigma=a.sigma,nominal_filter_r=spec.r.tolist(),noise_repeats=3,execution='CPU scalar neural recursion; FP32 network, FP64 algebra',weight_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'revision/consistent_imm.py',ROOT/'revision/train_causal.py',Path(__file__).with_name('dataset.py')]})
 (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');rows=[];examples={};began=time.perf_counter()
 for ti,record in enumerate(test):
  for mc in range(3):
   y=record['x'][:,[0,2]]+np.random.default_rng(81000+100*ti+mc).normal(0,a.sigma,(len(record['x']),2))
   if ti==0 and mc==0:examples.update(truth=record['x'],observation=y)
   for method in methods:
    row=dict(method=method,trajectory=record['id'],session=record['session'],helmet=record['helmet'],sigma_m=a.sigma,noise_trial=mc,training_seed=seed if method in ['IMM_prob_only','IMM_cov_only','IMM_KN','IMM_frame'] else None,failed=False)
    try:
     if method=='Origin':estimate=y@np.linalg.pinv(spec.h).T;u=None;diagnostic={}
     else:estimate,u,cov,diagnostic=filter_imm(y,spec,frame if method=='IMM_frame' else nets,learn_mix=method in ['IMM_prob_only','IMM_KN','IMM_frame'],learn_cov=method in ['IMM_cov_only','IMM_KN','IMM_frame'],adaptive=method=='IMM_adaptive')
     metric=trajectory_metrics(record['x'][:,[0,2]],estimate[:,[0,2]],2)
     if metric['peak_position_error_m']>1000:raise FloatingPointError('Predetermined numerical divergence threshold exceeded')
     error=np.linalg.norm(estimate[2:,[0,2]]-record['x'][2:,[0,2]],axis=1);row.update(metric,position_error_p95_m=float(np.quantile(error,.95)),diagnostics=diagnostic)
     if ti==0 and mc==0:
      examples[method]=estimate
      if u is not None:examples[method+'_probabilities']=u
    except (FloatingPointError,np.linalg.LinAlgError,ValueError,OverflowError) as e:row.update(failed=True,error=str(e))
    rows.append(row)
  if (ti+1)%10==0 or ti==len(test)-1:
   (a.output/'evaluation.json').write_text(json.dumps(dict(runs=rows,seconds=time.perf_counter()-began),indent=2)+'\n');np.savez_compressed(a.output/'example.npz',**examples)
   print('sigma',a.sigma,'seed',seed,'clips',ti+1,'/',len(test),'seconds',round(time.perf_counter()-began,1),flush=True)
 (a.output/'COMPLETE').write_text('Inspect failure counts; no model-probability accuracy claimed.\n')
if __name__=='__main__':main()

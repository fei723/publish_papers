"""Evaluate all frozen robot holdouts; no online use of reference pose/velocity."""
import argparse,hashlib,json,sys,time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from thor_magni_robot.dataset import load_dataset,load_holdouts
from revision.consistent_imm import filter_imm
from revision.train_causal import Predictor
from revision.metrics import trajectory_metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int);p.add_argument('--data',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--frame',type=Path);p.add_argument('--sigma',type=float,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    spec,_,_,_,source=load_dataset(a.data);records=load_holdouts(a.data);cal=json.loads(a.calibration.read_text());spec=replace(spec,q=np.array(cal['q']),r=np.array(cal['r']),transition=np.array(cal['transition']))
    bundle=torch.load(a.checkpoint,map_location='cpu',weights_only=False);seed=bundle['protocol']['seed'];nets=Predictor(bundle);frame=Predictor(torch.load(a.frame,map_location='cpu',weights_only=False)) if a.frame else None
    methods=['Origin','IMM_calibrated','IMM_adaptive','IMM_prob_only','IMM_cov_only','IMM_KN','IMM_frame'] if seed==17 else ['IMM_prob_only','IMM_KN'];assert seed!=17 or frame is not None
    protocol=dict(dataset=source,calibration=cal,training_seed=seed,sigma=a.sigma,nominal_R=spec.r.tolist(),noise_repeats=3,index_range=[a.start,a.stop],weight_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),execution='CPU scalar, FP32 network and FP64 filter',source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'revision/consistent_imm.py',ROOT/'revision/train_causal.py',ROOT/'thor_magni_robot/dataset.py']})
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');rows=[];examples={};chosen={c:next(i for i,r in enumerate(records) if r['cohort']==c) for c in sorted({r['cohort'] for r in records})};began=time.perf_counter()
    (a.output/'example_manifest.json').write_text(json.dumps({c:{k:v for k,v in records[i].items() if k!='x'} for c,i in chosen.items()},indent=2)+'\n')
    for i,r in enumerate(records):
        if i<a.start or (a.stop is not None and i>=a.stop):continue
        for trial in range(3):
            y=r['x'][:,[0,2]]+np.random.default_rng(91000+100*i+trial).normal(0,a.sigma,(len(r['x']),2));example=i in chosen.values() and trial==0;prefix=r['cohort']+'__'
            if example:examples.update({prefix+'truth':r['x'],prefix+'observation':y})
            for method in methods:
                row=dict(method=method,trajectory=r['id'],session=r['session'],date=r['date'],cohort=r['cohort'],split=r['split'],sigma_m=a.sigma,noise_trial=trial,training_seed=seed if method not in ['Origin','IMM_calibrated','IMM_adaptive'] else None,failed=False)
                try:
                    if method=='Origin':estimate=y@np.linalg.pinv(spec.h).T;u=None;diag={}
                    else:estimate,u,cov,diag=filter_imm(y,spec,frame if method=='IMM_frame' else nets,learn_mix=method in ['IMM_prob_only','IMM_KN','IMM_frame'],learn_cov=method in ['IMM_cov_only','IMM_KN','IMM_frame'],adaptive=method=='IMM_adaptive')
                    metrics=trajectory_metrics(r['x'][:,[0,2]],estimate[:,[0,2]],2)
                    if metrics['peak_position_error_m']>1000:raise FloatingPointError('Predetermined numerical failure threshold')
                    row.update(metrics,position_error_p95_m=float(np.quantile(np.linalg.norm(estimate[2:,[0,2]]-r['x'][2:,[0,2]],axis=1),.95)),diagnostics=diag)
                    if example:
                        examples[prefix+method]=estimate
                        if u is not None:examples[prefix+method+'_probabilities']=u
                except (FloatingPointError,np.linalg.LinAlgError,ValueError,OverflowError) as e:row.update(failed=True,error=str(e))
                rows.append(row)
        if (i+1)%10==0 or i==min(len(records),a.stop or len(records))-1:
            (a.output/'evaluation.json').write_text(json.dumps(dict(runs=rows,seconds=time.perf_counter()-began),indent=2)+'\n');np.savez_compressed(a.output/'examples.npz',**examples);print('sigma',a.sigma,'seed',seed,'clips',i+1,'/',len(records),'elapsed',round(time.perf_counter()-began,1),flush=True)
    (a.output/'COMPLETE').write_text('All holdout clips attempted; inspect failure counts.\n')
if __name__=='__main__':main()

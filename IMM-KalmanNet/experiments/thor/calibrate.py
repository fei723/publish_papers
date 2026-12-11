"""Validation-only selection, balanced first by person then by recording."""
import argparse,concurrent.futures,json,multiprocessing,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from thor.dataset import load_dataset
from revision.run_benchmark import calibration
from revision.consistent_imm import filter_imm
from revision.metrics import trajectory_metrics


def balanced(values):
 sessions=sorted({r['session'] for r in values})
 return float(np.mean([np.mean([np.mean([r['rmse'] for r in values if r['session']==session and r['helmet']==helmet]) for helmet in sorted({r['helmet'] for r in values if r['session']==session})]) for session in sessions]))


def assess(task):
 spec,records,factor,stay=task;n=len(spec.a);transition=np.full((n,n),(1-stay)/(n-1));np.fill_diagonal(transition,stay);candidate=replace(spec,q=spec.q*factor,transition=transition);scores=[]
 for i,record in enumerate(records):
  y=record['x'][:,[0,2]]+np.random.default_rng(71000+i).normal(0,.05,(len(record['x']),2))
  estimate,*_=filter_imm(y,candidate)
  scores.append(dict(session=record['session'],helmet=record['helmet'],rmse=trajectory_metrics(record['x'][:,[0,2]],estimate[:,[0,2]],2)['rmse_position_m']))
 return dict(q_multiplier=factor,stay=stay,recording_balanced_rmse_m=balanced(scores))


def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
 spec,train,val,_,source=load_dataset(a.data);spec=calibration(spec,train)
 tasks=[(spec,val,q,stay) for q in [.1,1.,10.] for stay in [.8,.95,.995]]
 with concurrent.futures.ProcessPoolExecutor(max_workers=9,mp_context=multiprocessing.get_context('spawn')) as pool:grid=list(pool.map(assess,tasks))
 best=min(grid,key=lambda r:r['recording_balanced_rmse_m']);n=len(spec.a);transition=np.full((n,n),(1-best['stay'])/(n-1));np.fill_diagonal(transition,best['stay'])
 a.output.write_text(json.dumps(dict(selected=best,grid=grid,q=(spec.q*best['q_multiplier']).tolist(),r=spec.r.tolist(),transition=transition.tolist(),source=source),indent=2)+'\n');print('SELECTED',best,flush=True)
if __name__=='__main__':main()

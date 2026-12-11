"""Recompute predetermined first two holdouts, using frozen saved calibration."""
import json,sys,argparse
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from revision.consistent_imm import Spec,filter_imm
from revision.run_benchmark import dataset,observation,digest
from revision.train_causal import Predictor
from revision.metrics import trajectory_metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);rows=[]
 for kind in ['cvct','rml','mujoco']:
  path=a.runs/f'final_{kind}_seed29';protocol=json.loads((path/'protocol.json').read_text());saved=json.loads((path/'evaluation.json').read_text())['runs']
  data=None if kind=='cvct' else a.archive/('data/rml7_selected.csv.gz' if kind=='rml' else 'data/mujoco_10hz')
  _,_,_,test,_=dataset(kind,data,2,'physical_heading' if kind=='rml' else 'legacy',201 if kind=='rml' else 70000 if kind=='cvct' else None)
  spec=Spec(np.asarray(protocol['a']),np.asarray(protocol['h']),np.asarray(protocol['transition']),np.asarray(protocol['q']),np.asarray(protocol['r']),(0,1) if kind=='rml' else (0,2),kind)
  cp=a.archive/f'models/release_{kind}_window_seed29/weights.pt';assert digest(cp)==protocol['weight_sha256'];predictor=Predictor(torch.load(cp,map_location='cpu',weights_only=False))
  for i,rec in enumerate(test):
   y=observation(rec,spec,81000+100*i);estimate,*_=filter_imm(y,spec,predictor,True,True);metric=trajectory_metrics(rec['x'][:,spec.position],estimate[:,spec.position],2)['rmse_position_m']
   target=next(z for z in saved if z['trajectory']==rec['id'] and z['method']=='IMM_KN' and z['noise_trial']==0)['rmse_position_m'];difference=abs(metric-target)
   assert difference<1e-12,(kind,i,difference)
   rows.append(dict(dataset=kind,trajectory=rec['id'],rmse_position_m=metric,absolute_difference_m=difference))
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(scope='first two predetermined holdouts per dataset, full trajectories, noise trial 0, training seed 29; frozen calibration, no tuning',runs=rows),indent=2));print(a.output)
if __name__=='__main__':main()

"""Audit learned-recursion sensitivity; batching is diagnostic, never authoritative."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from revision.run_benchmark import dataset,digest
from revision.train_causal import Predictor
from revision.batched import BatchPredictor,filter_batch
from revision.consistent_imm import filter_imm

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=ROOT/'artifacts/revision_20261210');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 spec,_,_,test,_=dataset('mujoco',a.archive/'data/mujoco_10hz',2)
 checkpoint=a.archive/'models/release_mujoco_window_seed17/weights.pt';bundle=torch.load(checkpoint,map_location='cpu',weights_only=False)
 observations=[r['x'][:30,[0,2]]+np.random.default_rng(i).normal(0,.02,(30,2)) for i,r in enumerate(test)]
 batch=filter_batch(observations,spec,BatchPredictor(bundle,'cpu'),True,True);rows=[]
 for i,y in enumerate(observations):
  scalar=filter_imm(y,spec,Predictor(bundle),True,True);again=filter_imm(y,spec,Predictor(bundle),True,True)
  later=y.copy();later[20:]+=1;changed=filter_imm(later,spec,Predictor(bundle),True,True)
  assert np.array_equal(scalar[0],again[0]);assert np.array_equal(scalar[0][:20],changed[0][:20])
  rows.append(dict(trajectory=test[i]['id'],max_state_difference=float(np.max(abs(scalar[0]-batch[0][i]))),max_position_difference_m=float(np.max(abs(scalar[0][:,[0,2]]-batch[0][i][:,[0,2]]))),max_mode_weight_difference=float(np.max(abs(scalar[1]-batch[1][i]))),first_update_state_difference=float(np.max(abs(scalar[0][2]-batch[0][i,2]))),scalar_repeat_equal=True,scalar_prefix_causal=True))
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(weight_sha256=digest(checkpoint),samples=30,precision='FP32 network, FP64 recursive algebra; CPU single-thread',purpose='numerical stress audit, not final performance evaluation',conclusion='Use scalar learned inference for authoritative evaluation. SPD alone does not ensure rollout robustness to arithmetic perturbations.',runs=rows),indent=2));print(a.output)
if __name__=='__main__':main()

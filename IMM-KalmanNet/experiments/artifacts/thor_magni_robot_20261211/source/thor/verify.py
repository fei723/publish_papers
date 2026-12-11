"""Audit split isolation, evaluation completeness and causal scalar inference."""
import argparse,json,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from thor.dataset import load_dataset
from thor.download_data import HASHES
from revision.train_causal import Predictor
from revision.consistent_imm import filter_imm


def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 spec,train,val,test,source=load_dataset(a.data);manifest=json.loads((a.data/'records.json').read_text());groups=[{r['session'] for r in group} for group in [train,val,test]]
 assert all(not groups[i]&groups[j] for i in range(3) for j in range(i));assert list(map(len,[train,val,test]))==[26,13,32]
 assert all(r['md5']==HASHES[r['session']+'_6D.tsv'] for r in manifest['audit'])
 cal=json.loads(a.calibration.read_text());spec=replace(spec,q=np.array(cal['q']),r=np.array(cal['r']),transition=np.array(cal['transition']));bundle=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 example=np.load(a.evaluation/'sigma05_seed17/example.npz');y=example['observation'];expected=test[0]['x'][:,[0,2]]+np.random.default_rng(81000).normal(0,.05,(len(test[0]['x']),2));np.testing.assert_array_equal(y,expected)
 def infer(obs):return filter_imm(obs,spec,Predictor(bundle),learn_mix=True,learn_cov=True)[0]
 estimate=infer(y);np.testing.assert_allclose(estimate,example['IMM_KN'],rtol=0,atol=1e-12)
 altered=y.copy();altered[80:]+=5;counter=infer(altered);np.testing.assert_allclose(estimate[:80],counter[:80],rtol=0,atol=1e-12)
 rows=[]
 for sigma in ['02','05','10']:
  for seed in [17,29,41]:
   d=a.evaluation/f'sigma{sigma}_seed{seed}';assert (d/'COMPLETE').exists();part=json.loads((d/'evaluation.json').read_text())['runs'];assert {r['trajectory'] for r in part}=={r['id'] for r in test};rows+=part
 assert len(rows)==3168;assert not any(r['failed'] for r in rows)
 report=dict(split_counts=list(map(len,[train,val,test])),disjoint_recordings=True,official_6d_md5_matches=8,method_run_records=len(rows),numerical_failures=0,saved_example_reproduction_max_abs=float(np.max(np.abs(estimate-example['IMM_KN']))),future_observation_perturbation_prefix_max_abs=float(np.max(np.abs(estimate[:80]-counter[:80]))),torch=torch.__version__,numpy=np.__version__,checks='passed')
 a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

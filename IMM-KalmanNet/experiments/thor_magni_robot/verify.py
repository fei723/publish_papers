"""Verify isolation, numerical completeness, causal inference and saved outputs."""
import argparse,json,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from thor_magni_robot.dataset import load_dataset,load_holdouts
from revision.consistent_imm import filter_imm
from revision.train_causal import Predictor


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    manifest=json.loads((a.data/'records.json').read_text());records=manifest['records'];splits=['train','validation','test','external_test'];dates=[{r['date'] for r in records if r['split']==s} for s in splits];sessions=[{r['session'] for r in records if r['split']==s} for s in splits]
    assert all(not dates[i]&dates[j] for i in range(4) for j in range(i));assert all(not sessions[i]&sessions[j] for i in range(4) for j in range(i));assert [sum(r['split']==s for r in records) for s in splits]==[36,18,16,59];assert all(r['agent']=='DARKO_Robot' and 201<=r['samples']<=401 for r in records);assert manifest['official_loader_check']['official_loader_matches']
    spec,*_=load_dataset(a.data);cal=json.loads((a.runs/'calibration.json').read_text());spec=replace(spec,q=np.array(cal['q']),r=np.array(cal['r']),transition=np.array(cal['transition']));bundle=torch.load(a.runs/'models/window_seed17/weights.pt',map_location='cpu',weights_only=False);holdouts=load_holdouts(a.data);z=np.load(a.runs/'evaluation/sigma05_seed17/examples.npz');y=z['SC3A__observation'];truth=holdouts[0]['x'];expected=truth[:,[0,2]]+np.random.default_rng(91000).normal(0,.05,(len(truth),2));np.testing.assert_array_equal(y,expected)
    estimate=filter_imm(y,spec,Predictor(bundle),True,True)[0];np.testing.assert_allclose(estimate,z['SC3A__IMM_KN'],rtol=0,atol=1e-12);other=y.copy();other[80:]+=5;changed=filter_imm(other,spec,Predictor(bundle),True,True)[0];np.testing.assert_allclose(estimate[:80],changed[:80],rtol=0,atol=1e-12)
    rows=[]
    for sigma in ['02','05','10']:
        for seed in [17,29,41]:
            directory=a.runs/f'evaluation/sigma{sigma}_seed{seed}';assert (directory/'COMPLETE').exists();part=json.loads((directory/'evaluation.json').read_text())['runs'];assert {r['trajectory'] for r in part}=={r['id'] for r in holdouts};rows+=part
    assert len(rows)==7425
    output=dict(counts=dict(zip(splits,[36,18,16,59])),recordings=dict(zip(splits,map(len,sessions))),date_disjoint=True,recording_disjoint=True,robot_only=True,official_schema_verified=True,method_run_records=len(rows),numerical_failures=sum(r['failed'] for r in rows),saved_example_max_abs=float(np.max(np.abs(estimate-z['SC3A__IMM_KN']))),causal_prefix_max_abs=float(np.max(np.abs(estimate[:80]-changed[:80]))),torch=torch.__version__,numpy=np.__version__,checks='passed; inspect numerical failure count separately')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
if __name__=='__main__':main()

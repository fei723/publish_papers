"""Authoritative CPU scalar evaluation on the original 130 formal holdout trajectories."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from joint_qr_bench.data import load
from joint_qr_bench.model import QRNet,rollout
from revision.run_benchmark import observation
from revision.run_final import score


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['cvct','rml','mujoco'],required=True);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=False);spec,_,_,records,meta=load(a.dataset,a.artifact);bundle=torch.load(a.weights,map_location='cpu',weights_only=False);assert bundle['dataset']==a.dataset;net=QRNet(**bundle['config']);net.load_state_dict(bundle['state']);net.eval();trials=3 if a.dataset=='mujoco' else 1;rows=[];examples={};started=time.perf_counter();protocol=dict(dataset=a.dataset,seed=bundle['seed'],checkpoint_selection='validation trajectory RMSE only',selected_step=bundle['best_step'],weight_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),original_holdout_protocol=str(a.artifact/f'runs/final_{a.dataset}_seed17/protocol.json'),execution='CPU scalar FP32 GRU and FP64 filtering',scope='Exploratory re-evaluation of previously inspected formal holdout, not blind confirmation',source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('data.py')]});(a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for i,r in enumerate(records):
        for trial in range(trials):
            y=observation(r,spec,81000+100*i+trial)
            try:
                with torch.inference_mode():est,u,cov,lr,lq=rollout(torch.as_tensor(y[None],dtype=torch.float64),spec,net)
                x=est[0].numpy();prob=u[0].numpy();pc=cov[0].numpy();diagnostics=dict(mean_Q_multiplier=float(lq[:,2:].exp().mean()),mean_R_multipliers=lr[:,2:].exp().mean((0,1)).numpy().tolist());row=score(r,y,x,prob,pc,diagnostics,spec,'Joint_QR',trial,bundle['seed'])
                if not np.isfinite(x).all():row.update(failed=True,error='Nonfinite estimate')
                if i==0 and trial==0:
                    examples.update(truth=r['x'],observation=y,Joint_QR=x,Joint_QR_probabilities=prob,Joint_QR_covariance=pc,logR=lr[0].numpy(),logQ=lq[0].numpy())
                    if r['mode'] is not None:examples['mode']=r['mode']
            except (FloatingPointError,ValueError,np.linalg.LinAlgError,RuntimeError) as e:row=dict(method='Joint_QR',trajectory=r['id'],noise_trial=trial,training_seed=bundle['seed'],failed=True,error=str(e))
            rows.append(row)
        if (i+1)%10==0 or i==len(records)-1:
            (a.output/'evaluation.json').write_text(json.dumps(dict(runs=rows,seconds=time.perf_counter()-started),indent=2)+'\n');np.savez_compressed(a.output/'example.npz',**examples);print(a.dataset,bundle['seed'],'trajectories',i+1,'/',len(records),'seconds',round(time.perf_counter()-started,1),flush=True)
    (a.output/'COMPLETE').write_text('All formal holdout trajectories attempted; inspect failures.\n')
if __name__=='__main__':main()

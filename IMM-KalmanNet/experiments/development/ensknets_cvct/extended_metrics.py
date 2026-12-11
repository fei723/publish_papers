"""Same-observation velocity and mode diagnostics, never test-set selection."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from common import RUN,CACHE,SUITE,reference,dump
from model import CVCTFusion,expert_rollout
from cvct_core import gen_switching_traj
from revision.batched import BatchPredictor,filter_batch
from candidates.structured_imm.adapter import build_model,prepare


def measure(est,prob,cache,modes):
 rows=[]
 for i,r in enumerate(cache['validation']):
  err=est[i,2:]-r['x'][2:];row=dict(trajectory=i)
  for T in [600,2500]:
   e=err[:T-2];row[f'position_rmse_{T}_m']=float(np.sqrt(np.mean(np.sum(e[:,[0,2]]**2,axis=1))))
   row[f'velocity_rmse_{T}_mps']=float(np.sqrt(np.mean(np.sum(e[:,[1,3]]**2,axis=1))))
  row['mode_accuracy']=float(np.mean(prob[i].argmax(-1)==modes[i,2:]))
  rows.append(row)
 return dict(rows=rows,means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='trajectory'})


def main():
 torch.set_num_threads(1);c=torch.load(CACHE,map_location='cpu',weights_only=False);s=c['spec'];records=c['validation'];modes=[]
 for i,r in enumerate(records):
  x,_,m,*_=gen_switching_traj(list(s.a),[s.h]*2,len(r['x']),np.random.default_rng(50000+i));np.testing.assert_allclose(x.T,r['x'],atol=1e-10,rtol=1e-10);modes.append(m)
 modes=np.asarray(modes);ys=[r['y'] for r in records];result=[]
 for seed in [17,29,41]:
  bundle=torch.load(SUITE/f'runs/exp1_cvct_development_20261211/original_window10_seed{seed}/weights.pt',map_location='cpu',weights_only=False)
  est,prob,_,_=filter_batch(ys,s,BatchPredictor(bundle,device='cpu'),learn_mix=True,learn_cov=True)
  result.append(dict(method='Original_IMMKN',seed=seed,**measure(est,prob[:,2:],c,modes)))
  ck=torch.load(SUITE/f'runs/exp1_cvct_structured_v1_20261211/joint_seed{seed}/weights.pt',map_location='cpu',weights_only=False)
  net,u=build_model(s,ck['model_config']);net.load_state_dict({k:v.double() for k,v in ck['state'].items()});net.eval()
  y=torch.tensor(np.stack(ys),dtype=torch.float64);yn,_,off=prepare(y,net.H,s.position,u)
  with torch.inference_mode():
   est,_,d=net.rollout(yn);est=(est*u+off).numpy();prob=d['probability'].numpy()
  result.append(dict(method='Structured_IMMKN',seed=seed,**measure(est,prob,c,modes)))
  dump(RUN/'extended_metrics.partial.json',dict(scope='same validation observations; not test',results=result))
  print('IMM diagnostics finished',seed,flush=True)
 # The archived IMM diagnostics can run while the last Ens seed is training.
 started=time.time()
 while not all((RUN/f'seed{k}/COMPLETE').exists() for k in [17,29,41]):
  if (RUN/'status.json').exists() and json.loads((RUN/'status.json').read_text())['phase']=='completed with failures':raise RuntimeError('Ens training failed')
  if time.time()-started>3600:raise TimeoutError('Ens training did not finish')
  time.sleep(5)
 for seed in [17,29,41]:
  ck=torch.load(RUN/f'seed{seed}/weights.pt',map_location='cpu',weights_only=False)
  u=float(np.sqrt(np.exp(np.log(np.diag(s.r)).mean())));y=torch.tensor(np.stack(ys),dtype=torch.float32);H=torch.tensor(s.h,dtype=torch.float32);yn,_,off=prepare(y,H,s.position,u)
  bank=[]
  for j in [0,1]:
   net=reference.GainExpert(s.a[j],s.h,s.q/u**2,s.r/u**2);net.load_state_dict(torch.load(RUN/f'seed{seed}/expert{j}/weights.pt',map_location='cpu',weights_only=True));net.eval()
   with torch.inference_mode():bank.append(expert_rollout(net,yn,u)[0])
  net=CVCTFusion();net.load_state_dict(ck['state']);net.eval()
  with torch.inference_mode():est,logits=net(torch.stack(bank,2),yn);est=(est*u+off).numpy();prob=torch.softmax(logits[:,2:],-1).numpy()
  row=dict(method='EnsKNets_CVCT_2model',seed=seed,**measure(est,prob,c,modes))
  expected=json.loads((RUN/f'seed{seed}/full_validation.json').read_text())['mean_rmse_2500_m']
  if abs(row['means']['position_rmse_2500_m']-expected)>.002:raise AssertionError('CPU/GPU evaluation disagreement')
  result.append(row)
 summary=[]
 for name in ['Original_IMMKN','Structured_IMMKN','EnsKNets_CVCT_2model']:
  rows=[r for r in result if r['method']==name];summary.append(dict(method=name,statistics={k:dict(mean=float(np.mean([r['means'][k] for r in rows])),seed_sd=float(np.std([r['means'][k] for r in rows],ddof=1))) for k in rows[0]['means']}))
 dump(RUN/'extended_metrics.json',dict(scope='same 8 validation trajectories; no test evaluation',results=result,summary=summary,
  caveat='Ens mode head has auxiliary true-mode supervision; IMM probability is likelihood posterior. Accuracy definitions agree here because model sets match, but objectives differ.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
 print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()

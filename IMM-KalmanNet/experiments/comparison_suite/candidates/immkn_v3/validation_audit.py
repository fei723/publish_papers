"""Validation-only frozen network sensitivity. This does not alter model selection."""
import csv,json,sys,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from .model import V3,tensor
from candidates.nclt27.controls import setup,tr,metrics

@torch.no_grad()
def audit(job):
    day,seed,mask=job
    (m,g,t,h),_=tr.load(day)
    net=V3(R=R)
    if seed:
        net=V3.from_weights(folder/f'{seed}_{step}.pt',R=R)
    if mask=='no_R':
        net.rhead.weight.zero_();net.rhead.bias.zero_()
    if mask in ('no_Q','no_Pi'):
        ix=slice(0,1) if mask=='no_Q' else slice(1,None)
        net.head.weight[ix].zero_();net.head.bias[ix].zero_()
    q=[];r=[]
    net.head.register_forward_hook(lambda mod,inputs,z:q.append(z[:,0].tanh().exp().item()))
    net.rhead.register_forward_hook(lambda mod,inputs,z:r.append(z.tanh().exp().numpy()[0]))
    y=net(tensor(g)[None],tensor(m)[None])[0][0].numpy()
    result=metrics(np.vstack((np.zeros(7),y)),g,t,h)
    errors=np.linalg.norm(y[1:,:2]-t[2:],axis=1)
    valid=np.isfinite(g[2:]).all(1)
    obs=float(np.sqrt(np.mean(errors[valid]**2)))
    missing=result['missing']
    assert abs((valid.mean()*obs**2+(1-valid.mean())*missing**2)**.5-result['rmse'])<1e-7
    np.savez_compressed(folder/f'audit{suffix}_{day}_{seed}_{mask}.npz',errors=errors,valid=valid)
    return dict(date=day,seed=seed,mask=mask,rmse=result['rmse'],gps_present=obs,gps_missing=missing,
                missing_fraction=1-valid.mean(),q_multiplier=float(np.mean(q)),
                r_multiplier=float(np.array(r)[1:][valid].mean()))

if __name__=='__main__':
    torch.set_num_threads(1)
    R=setup(Path(sys.argv[1]));folder=Path(sys.argv[2])/'nclt'
    step=int(sys.argv[3]) if len(sys.argv)>3 else 100
    suffix='' if step==100 else f'_{step}'
    variants=['full','no_R','no_Q','no_Pi'] if step==100 else ['full','no_R']
    jobs=[(d,seed,mask) for d in reversed(tr.splits['validation']) for seed in [0,17,29,41]
          for mask in (['initial'] if not seed else variants)]
    with mp.get_context('fork').Pool(14) as pool:results=pool.map(audit,jobs,chunksize=1)
    with (folder/f'validation_audit{suffix}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader();writer.writerows(results)
    for d in tr.splits['validation']:
        for k in ['initial',*variants]:
            values=[r for r in results if r['date']==d and r['mask']==k]
            print(d,k,{name:round(np.mean([r[name] for r in values]),4) for name in list(results[0])[3:]})

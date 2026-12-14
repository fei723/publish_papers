"""Frozen paired interventions on R only. Compare masks on exactly the same checkpoint."""
import sys,json,math,multiprocessing as mp
from pathlib import Path
import torch
import numpy as np
from .model import V3,tensor,plane
from .long_train import SEEDS
from .pilot import dataset,setup,tr,metrics,load,BASE

VARIANTS=('original','floor80','up_only','off','guard')
def abnormal(innovation,hp,u,base,ok):
    # Same threshold as the robust GPS update, evaluated BEFORE learned R scaling.
    e=u[:,None]@innovation
    cov=(hp*u[...,None,None]).sum(1)+base
    squared=(e@torch.linalg.solve(cov,e.mT)).flatten()
    return (ok & (squared>2.5**2))[:,None]

def transform(d,mode,flag=None):
    if mode=='original':return d
    if mode=='floor80':return d.clamp_min(math.log(.8))
    if mode=='up_only':return d.clamp_min(0.)
    if mode=='off':return torch.zeros_like(d)
    if mode=='guard':return torch.where(flag,d.clamp_min(0.),d)
    raise ValueError(mode)

class Intervention(V3):
    def r_log_scale(self,h,innovation,hp,u,base,ok):
        dr=super().r_log_scale(h,innovation,hp,u,base,ok)
        args=[a.chunk(len(VARIANTS))[-1] for a in (innovation,hp,u,base,ok)]
        flag=abnormal(*args)
        out=torch.cat([transform(x,v,flag) for x,v in zip(dr.chunk(len(VARIANTS)),VARIANTS)])
        if self.robot:
            self.scales.append(out.exp().cpu().numpy())
            self.flags.append(flag.item())
        return out

def read(f):
    return json.loads(f.read_text())

@torch.no_grad()
def run(job):
    task,seed,step,phase,part=job
    robot=task=='nclt'
    src=source/task if robot else source/task/str(seed)
    net=Intervention.from_weights(src/f'{seed}_{step}.pt',**({'R':R} if robot else {'s':spec}))
    net.scales=[];net.flags=[]
    net.eval()
    if robot:
        (m,g,t,h),_=tr.load(part)
        states=net(tensor(g)[None].repeat(len(VARIANTS),1,1),tensor(m)[None].repeat(len(VARIANTS),1,1))[0].numpy()
        sc=np.stack(net.scales,1)[:,1:]
        valid=np.isfinite(g[2:]).all(1)
        errors=np.linalg.norm(states[:,1:,:2]-t[None,2:,:],axis=-1)
        np.savez_compressed(out/f'{task}_{seed}_{step}_{part}.npz',error=errors,valid=valid,factors=sc,guard=np.array(net.flags[1:]))
        result={}
        for i,v in enumerate(VARIANTS):
            x=np.vstack((np.zeros(7),states[i]))
            r=metrics(x,g,t,h)
            r.update(present=float(np.mean(errors[i,valid]**2)**.5),
                     mean_factor=float(sc[i,valid].mean()),down_fraction=float((sc[i,valid]<1.).mean()))
            result[v]=r
    else:
        rows=val if phase=='validation' else test
        L=600 if phase=='validation' else 2500
        y,t=[tensor(np.stack([row[j][:L] for row in rows])) for j in (1,2)]
        x,u,_,_=net(y.repeat(len(VARIANTS),1,1))
        e=(plane(x)[...,:2]-t[:,2:].repeat(len(VARIANTS),1,1)).square().sum(-1).reshape(len(VARIANTS),len(rows),-1).numpy()
        result={v:dict(rmse=float(np.sqrt(e[i].mean(-1)).mean())) for i,v in enumerate(VARIANTS)}
        if phase=='test':
            modes=load('cvct',BASE)[3]
            mask=np.stack([np.convolve(np.r_[False,np.diff(r['mode'])!=0],[1,1,1])[:L][2:]>0 for r in modes])
            prob=u.reshape(len(VARIANTS),len(rows),-1,2).argmax(-1).numpy()
            acc=(prob==np.stack([r['mode'][2:] for r in modes])).mean((1,2))
            for i,v in enumerate(VARIANTS):
                result[v].update(switch=float(np.mean(np.sqrt((e[i]*mask).sum(1)/mask.sum(1)))),accuracy=float(acc[i]))
    key='original'
    if phase=='validation':
        ref=read(src/'validation.json')['scores'][str(seed)][str(step)]['records'][part]['rmse']
    else:
        ref=read(src/'after_fit.json')[str(seed)]['records'][part]['rmse']
    np.testing.assert_allclose(result[key]['rmse'],ref,rtol=1e-7,atol=1e-7)
    return dict(task=task,seed=seed,step=step,phase=phase,record=part,values=result)

if __name__=='__main__':
    torch.set_num_threads(1)
    data,source,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=False)
    R=setup(data)
    spec,(_,val,test),_=dataset('cvct')
    jobs=[]
    for task in ['nclt','cvct']:
        for seed in SEEDS:
            src=source/task if task=='nclt' else source/task/str(seed)
            v=read(src/'validation.json')
            assert read(src/'protocol.json')['length']==256 and read(src/'protocol.json')['truncation']==32
            picked=v['trained'][str(seed)]
            for phase in ['validation','test']:
                steps=[100,200,300] if phase=='validation' and task=='nclt' else [picked]
                for step in steps:
                    for part in tr.splits[phase] if task=='nclt' else [phase]:
                        jobs.append((task,seed,step,phase,part))
    (out/'plan.json').write_text(json.dumps(dict(variants=VARIANTS,jobs=jobs,selection='same prior best nonzero validation checkpoint for all interventions; no refit'),indent=2))
    with mp.get_context('fork').Pool(16) as pool,(out/'scores.jsonl').open('x') as f:
        for row in pool.imap_unordered(run,jobs,chunksize=1):
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(row['task'],row['seed'],row['step'],row['record'],[round(v['rmse'],3) for v in row['values'].values()],flush=True)

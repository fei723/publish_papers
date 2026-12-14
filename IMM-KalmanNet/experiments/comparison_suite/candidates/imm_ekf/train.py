"""Matched neural residual ablations. No holdout in optimization or selection."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from .neural import Policy,constants,history,forward,infer,tensor
from .filter import wrap

def data(src,part):
    params=np.load(src/'fit.npz')
    r=np.load(src/('test.npz' if part=='test' else 'train.npz'))
    start=int(params['start']) if part=='val' else 0
    end=int(params['cut']) if part=='train' else len(r['gps'])
    m=r['measure'][5*start:5*(end-1)+1].copy()
    m[1:,1]=r['gyro'][5*start:5*(end-1)]
    return m,r['gps'][start:end],r['truth'][start:end],r['ref'][start:end]

def score(data,net,base,cfg,dest=None):
    m,g,t,h=data
    x,u,f,pi=infer(m,g,net,base,cfg)
    e=np.linalg.norm(x[10::5,:2]-t[2:],axis=1)
    if not np.isfinite(e).all():raise FloatingPointError('nonfinite rollout')
    miss=~np.isfinite(g[2:]).all(1)
    turn=(abs(wrap(np.diff(h)))[1:]>=np.deg2rad(10))&(np.linalg.norm(np.diff(t,axis=0),axis=1)[1:]>=.1)
    ct=u[10::5].argmax(-1)==3
    edges=np.diff(np.r_[0,miss,0])
    a,b=max(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)),key=lambda q:q[1]-q[0])
    rms=lambda z:float(np.sqrt(np.mean(z**2)))
    if dest is not None:np.savez_compressed(dest,x=x,u=u,factors=f,pi=pi)
    return dict(rmse=rms(e),missing=rms(e[miss]),turn=rms(e[turn]),long_gap=rms(e[a:b]),
                precision=float((turn&ct).sum()/max(1,ct.sum())),recall=float(ct[turn].mean()),
                yaw=rms(np.rad2deg(wrap(x[10::5,3]-h[2:]))),peak=float(e.max()),
                gyro_scale=float(f[:,0].mean()),gps_scale=float(f[4::5,1][np.isfinite(g[1:]).all(1)].mean()),
                ct_weight=float(u[10::5,3][turn].mean()))

def train(src,root,variant,seed,steps=240):
    assert variant in ('gyro','gps','both','pi','full')
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=np.random.default_rng(1000+seed)
    dest=root/f'{variant}_{seed}';dest.mkdir(parents=True,exist_ok=False)
    cfg={k:json.loads((src/'imm_avg.json').read_text())[k] for k in ('q','gyro','yaw')}
    base=constants(np.load(src/'fit.npz')['R'],cfg)
    m,g,t,h=data(src,'train');val=data(src,'val')
    net=Policy(variant);opt=torch.optim.Adam(net.parameters(),lr=.002)
    log=[];best=np.inf;start=time.time()
    frames=16
    starts=np.flatnonzero(np.isfinite(g[:-frames]).all(1))
    for step in range(steps+1):
        if step:
            j=rng.choice(starts,8)
            ix=j[:,None]+np.arange(frames+1)
            M=m[5*j[:,None]+np.arange(5*frames+1)]
            Y=g[ix]
            feat=torch.stack([history(v,y) for v,y in zip(M,Y)])
            est,_,kl,f=forward(tensor(M),tensor(Y),feat,net,base)
            err=est[:,3:,:2]-tensor(t[ix[:,4:]])
            loss=err.square().sum(-1).mean()/base[4].trace()+.25*kl+.002*f.log().square().mean()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        if step%60==0 or step==steps:
            metrics=score(val,net,base,cfg)
            log.append(dict(step=step,validation=metrics,seconds=time.time()-start))
            if metrics['rmse']<best:
                best=metrics['rmse'];chosen=step
                torch.save(net.state_dict(),dest/'best.pt')
            print(dest.name,step,round(metrics['rmse'],4),chosen,round(time.time()-start,1),flush=True)
            (dest/'history.json').write_text(json.dumps(log,indent=2))
    net.load_state_dict(torch.load(dest/'best.pt',weights_only=True))
    test=score(data(src,'test'),net,base,cfg,dest/'track.npz')
    if chosen==0:np.testing.assert_allclose(test['rmse'],json.loads((src/'imm_avg.json').read_text())['rmse'],atol=1e-7)
    (dest/'result.json').write_text(json.dumps(dict(variant=variant,seed=seed,selected=chosen,config=cfg,test=test),indent=2,allow_nan=False))

if __name__=='__main__':train(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))

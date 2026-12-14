"""320 s rollout, 16 s gradient truncation. Test after validation selection."""
from pathlib import Path
import json,sys,time
import torch
import numpy as np
from .train import data,score
from .neural import Policy,constants,history,forward,tensor

def batch(m,g,t,mode,rng,noise_rng):
    all_i=np.arange(len(g)-320)
    valid=np.isfinite(g).all(1)
    matched=mode in ('reset','paired')
    mask=valid[all_i[:,None]+16*np.arange(20)].all(1) if matched else valid[all_i]
    start=rng.choice(all_i[mask],8)
    ix=start[:,None]+np.arange(321)
    M=m[5*start[:,None]+np.arange(1601)]
    Y=g[ix].copy()
    if mode in ('outage','joint'):
        for y in Y:
            if noise_rng.random()<.5:
                length=int(noise_rng.choice([30,60,120,180,240]))
                k=noise_rng.integers(16,321-length-16)
                y[k:k+length]=np.nan
    feat=torch.stack([history(v,y) for v,y in zip(M,Y)])
    return tensor(M),tensor(Y),tensor(t[ix]),feat

def train(src,root,mode,seed):
    assert mode in ('reset','paired','natural','outage','score','joint','gyro','gps','pi')
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=np.random.default_rng(seed+1000);noise_rng=np.random.default_rng(seed+2000)
    dest=root/f'{mode}_{seed}';dest.mkdir(parents=True,exist_ok=False)
    cfg={k:json.loads((src/'imm_avg.json').read_text())[k] for k in ('q','gyro','yaw')}
    base=constants(np.load(src/'fit.npz')['R'],cfg)
    m,g,t,_=data(src,'train');val=data(src,'val')
    net=Policy(mode if mode in ('gyro','gps','pi') else 'full')
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    log=[];best=anchor=np.inf;start=time.time()
    score_active=mode in ('score','joint')
    for step in range(1001):
        if step:
            i=(step-1)%20*16
            if i==0:
                M,Y,T,feat=batch(m,g,t,mode,rng,noise_rng);carry=None
            mb=M[:,5*i:5*i+81];yb=Y[:,i:i+17];fb=feat[:,5*i:5*i+81]
            if mode=='reset':
                carry=None
                fb=torch.stack([history(v,y) for v,y in zip(mb.numpy(),yb.numpy())])
            est,_,kl,f,carry,aux=forward(mb,yb,fb,net,base,carry,True,score_active)
            err=est[:,3:,:2]-T[:,i+4:i+17]
            loss=err.square().sum(-1).mean()/base[4].trace()+.25*kl+.002*f.log().square().mean()+.02*aux
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        if step%60==0 or step==1000:
            v=score(val,net,base,cfg)
            log.append(dict(step=step,validation=v,seconds=time.time()-start))
            if v['rmse']<best:
                best=v['rmse'];chosen=step
                torch.save(net.state_dict(),dest/'best.pt')
            if best<.999*anchor:anchor=best;last=step
            if step==240:
                early=chosen
                (dest/'at240.pt').write_bytes((dest/'best.pt').read_bytes())
            print(dest.name,step,round(v['rmse'],5),chosen,round(time.time()-start),flush=True)
            (dest/'history.json').write_text(json.dumps(log,indent=2))
            if step>=300 and step-last>=240:break
    test=data(src,'test')
    result=dict(mode=mode,seed=seed,steps=step,selected=chosen,selected240=early)
    for name in ('best','at240'):
        if name=='at240' and chosen==early:
            result[name]=result['best'];continue
        net.load_state_dict(torch.load(dest/(name+'.pt'),weights_only=True))
        result[name]=score(test,net,base,cfg,dest/(name+'.npz'))
    (dest/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':train(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))

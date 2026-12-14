"""Train-only temporally blocked split for the two raw recordings."""
import sys,time,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .model import Filter
from .raw import fit,xy,rmse
from .raw_filters import imm
from .run import pack

def records(root):
    def get(date):
        with np.load(root/(date+'.npz')) as data:
            return {k:data[k] for k in ('f','z','y','mode')}
    tr=get('2012-01-08')
    cut=int(len(tr['y'])*.75)
    split=np.flatnonzero(np.isfinite(tr['y'][cut:]).all(1))[0]+cut
    def portion(a,b):
        return {k:x[a:b-int(k in ('f','mode'))] for k,x in tr.items()}
    train=portion(0,cut)
    val=portion(split,len(tr['y']))
    offset,R,Pi,models=fit(train)
    s=SimpleNamespace(q=np.stack([p[1] for p in models[1:]]),r=R,a=np.tile(np.eye(2),(3,1,1)),h=np.eye(2),transition=Pi)
    def convert(r):
        b=xy(r['f']@np.stack([p[0] for p in models[1:]]).T)
        return 'raw',r['y']+offset,r['z'],np.concatenate([b[:1]*0,b])
    return s,tuple(convert(r) for r in (train,val,get('2013-04-05')))

def run(root,seed,kl,fixed_q=False):
    torch.set_num_threads(1);torch.manual_seed(seed)
    s,(tr,va,te)=records(root)
    tag=f'raw_{"kl" if kl else "plain"}_{seed}'
    if fixed_q: tag=tag.replace("plain","fixedq").replace("kl","fixedqkl")
    dest=root/tag;dest.mkdir(exist_ok=False)
    net=Filter(s,'raw')
    def predict(y,b,**kwargs):
        return net(y,b,diagnostic='no_q' if fixed_q else None,**kwargs)
    @torch.no_grad()
    def score(r,save=None):
        y,t,b=pack([r])
        x,u=predict(y,b)
        e=(x-t[:,2:])[0].numpy()
        if save:
            np.savez_compressed(dest/(save+'.npz'),p=x[0].numpy(),u=u[0].numpy())
        return dict(mean=rmse(e),missing=rmse(e[~np.isfinite(r[1][2:]).all(1)]),
                    confidence=float(u.max(-1).values.mean()))
    with torch.no_grad():
        y,t,b=pack([va])
        pred,u=predict(y,b)
        oracle,mu=imm(va[1][1:],va[3][2:],s.q,s.r,s.transition,initial=np.eye(2))
        np.testing.assert_allclose(pred[0].numpy(),oracle[1:],atol=1e-7)
        np.testing.assert_allclose(u[0].numpy(),mu[1:],atol=1e-7)
        assert np.isfinite(va[1][1]).all()
        # Teacher here uses the same P0=I and two-fix start as the learner.
        assert np.isfinite(pred.numpy()).all()
    base=score(te,'initial')
    log=[];start=time.time()
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    rng=np.random.default_rng(seed+1000)
    starts=np.flatnonzero(np.isfinite(tr[1][:-64]).all(1))
    best=float('inf')
    for step in range(1001):
        if step:
            samples=[('tr',*(a[j:j+64] for a in tr[1:])) for j in rng.choice(starts,12)]
            y,t,b=pack(samples)
            pred,_,penalty=predict(y,b,with_kl=True)
            loss=(pred[:,6:]-t[:,8:]).square().sum(-1).mean()/s.r.trace()+kl*penalty
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        if step%200==0:
            v=score(va)['mean']
            log.append([step,v,time.time()-start])
            print(tag,log[-1],flush=True)
            if v<best:
                best=v;selected=step;torch.save(net.state_dict(),dest/'model.pt')
    net.load_state_dict(torch.load(dest/'model.pt',weights_only=True))
    result=dict(split=[len(row[1]) for row in (tr,va,te)],initial=base,validation=log,
                selected=selected,test=score(te,'selected'))
    (dest/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),"--fixed-q" in sys.argv[4:])

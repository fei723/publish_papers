"""Development matrix; no holdout-based checkpoint selection."""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from .model import Filter,dataset


def pack(rows):
    N=max(len(y) for _,y,_,_ in rows)
    def padded(idx):
        return torch.tensor(np.stack([np.pad(r[idx],[(0,N-len(r[1]))]+[(0,0)]*(r[idx].ndim-1),
                    constant_values=np.nan if idx==1 else 0) for r in rows]),dtype=torch.double)
    return padded(1),padded(2),padded(3)


@torch.no_grad()
def evaluate(net,rows,save=None):
    y,t,b=pack(rows)
    pred,mu=net(y,b)
    err=(pred-t[:,2:]).square().sum(-1)
    vals=[]; examples={}
    for i,(name,Y,_,_) in enumerate(rows):
        n=len(Y)-2
        vals.append(float(err[i,:n].mean().sqrt()))
        if save:
            examples[f'p{i}']=pred[i,:n].numpy()
            examples[f'u{i}']=mu[i,:n].numpy()
    if not np.isfinite(vals).all(): raise FloatingPointError('invalid score')
    if save: np.savez_compressed(save,**examples)
    return dict(mean=float(np.mean(vals)),per_record=vals)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('bank');p.add_argument('method',choices=['cal','adaptive','r','res','qr','mix','full'])
    p.add_argument('seed',type=int);p.add_argument('root',type=Path)
    p.add_argument('--steps',type=int,default=300)
    args=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed+1000)
    dest=args.root/f'{args.bank}_{args.method}_{args.seed}'
    dest.mkdir(parents=True,exist_ok=False)
    s,(train,val,test),meta=dataset(args.bank)
    net=Filter(s,args.method)
    if args.bank=='cvct':
        val=[(i,y[:600],x[:600],b[:600]) for i,y,x,b in val]
    log=[];start=time.monotonic()
    best=float('inf')
    if net.learn:
        opt=torch.optim.Adam(net.parameters(),lr=.003)
    for step in range((args.steps if net.learn else 0)+1):
        if step:
            rows=[]
            for i in rng.integers(len(train),size=12):
                key,y,t,b=train[i]
                j=rng.integers(len(y)-63)
                while not np.isfinite(y[j]).all(): j=rng.integers(len(y)-63)
                rows.append((key,y[j:j+64],t[j:j+64],b[j:j+64]))
            y,t,b=pack(rows)
            pred,_=net(y,b)
            loss=(pred[:,6:]-t[:,8:]).square().mean()/s.r.trace()
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        if step%100==0 or step==args.steps:
            score=evaluate(net,val)['mean']
            log.append([step,score,time.monotonic()-start])
            print(dest.name,log[-1],flush=True)
            if score<best:
                best=score;chosen=step;state=copy.deepcopy(net.state_dict())
                torch.save(state,dest/'best.pt')
    net.load_state_dict(state)
    res=dict(bank=args.bank,method=args.method,seed=args.seed,metadata=meta,validation=log,
             selected=chosen,ids=[str(r[0]) for r in test],test=evaluate(net,test,dest/'tracks.npz'))
    print(dest.name,'test',res['test']['mean'],flush=True)
    (dest/'result.json').write_text(json.dumps(res,indent=2))

if __name__=='__main__': main()

"""Short three-seed v3 pilot. Fit without test feedback. Run from comparison_suite."""
import sys,time,json,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from .model import V3,tensor,plane
from candidates.immkn_v21.model import dataset,load,BASE
from candidates.nclt27.controls import setup,tr,metrics

def build(*,legacy_f3=False):
    return V3(R=R,legacy_f3=legacy_f3) if robot else V3(s,legacy_f3=legacy_f3)

@torch.no_grad()
def evaluate(job):
    tag,part,state=job
    net=build().eval()
    net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
    if robot:
        d=part
        (m,g,t,h),_=tr.load(d)
        a=net(tensor(g)[None],tensor(m)[None])[0][0].numpy()
        x=np.vstack([np.zeros((1,7)),a])
        result=metrics(x,g,t,h)
    else:
        rows=val if part=='validation' else test
        L=600 if part=='validation' else 2500
        y,t=[tensor(np.stack([r[i][:L] for r in rows])) for i in (1,2)]
        x,u,_,_=net(y)
        e=(plane(x)[...,:2]-t[:,2:]).square().sum(2).numpy()
        result=dict(rmse=float(np.sqrt(e.mean(1)).mean()))
        if part=='test':
            modes=load('cvct',BASE)[3]
            scores=[];acc=[]
            for i,r in enumerate(modes):
                z=r['mode']
                mask=np.convolve(np.r_[False,np.diff(z)!=0],[1,1,1])[:len(z)][2:]>0
                scores.append(np.sqrt(e[i,mask].mean()))
                acc.append((u[i].argmax(1).numpy()==z[2:]).mean())
            result.update(switch=float(np.mean(scores)),accuracy=float(np.mean(acc)))
    if not np.isfinite(list(result.values())).all():raise FloatingPointError(tag)
    return result

def schedule(pool,net,tag,stage):
    state={k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}
    torch.save(net.state_dict(),dest/(tag+'.pt'))
    dates=tr.splits[stage] if robot else [stage]
    return [(d,pool.apply_async(evaluate,((tag,d,state),))) for d in dates]

def collect(jobs):
    values={d:f.get() for d,f in jobs}
    return dict(mean={k:float(np.mean([v[k] for v in values.values()])) for k in next(iter(values.values()))},records=values)

def train_one(seed,pool):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+1000)
    net=build().to('cuda' if robot else 'cpu')
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    start=time.time();pending={}
    for step in range(1,(120 if robot else 200)+1):
        if robot:
            i=(step-1)%20*16
            if not i:
                starts=[rng.choice(valid) for _,valid in days]
                M,Y,T=[tensor(np.stack([a[k][j*stride:j*stride+320*stride+1] for (a,_),j in zip(days,starts)])).cuda()
                       for k,stride in [(0,5),(1,1),(2,1)]]
                carry=None
            x,_,reg,carry=net(Y[:,i:i+17],M[:,5*i:5*i+81],carry)
            err=x[:,3:,:2]-T[:,i+4:i+17]
            denom=R.trace()
        elif continuous:
            # Same optimization budget. Warm up only once per 620 predicted frames.
            j=(step-1)%10
            if not j:
                rows=[(train[i],rng.integers(len(train[i][1])-622)) for i in rng.choice(len(train),12)]
                y,t=[tensor(np.stack([r[k][a:a+622] for r,a in rows])) for k in [1,2]]
                carry=None
            start_idx=62*j
            x,_,reg,carry=net(y[:,start_idx+int(j>0):start_idx+64],carry=carry)
            err=plane(x)[:,6:,:2]-t[:,start_idx+8:start_idx+64]
            denom=s.r.trace()
        else:
            rows=[(train[i],rng.integers(len(train[i][1])-64)) for i in rng.choice(len(train),12)]
            y,t=[tensor(np.stack([r[k][j:j+64] for r,j in rows])) for k in [1,2]]
            x,_,reg,_=net(y)
            err=plane(x)[:,6:,:2]-t[:,8:]
            denom=s.r.trace()
        loss=err.square().sum(2).mean()/float(denom)+.01*reg
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%20==0:print(seed,step,float(loss.detach()),round(time.time()-start,1),flush=True)
        if step%(60 if robot else 100)==0:
            pending[step]=schedule(pool,net,f'{seed}_{step}','validation')
    return pending

def go(pool):
    baseline=build()
    valid0=schedule(pool,baseline,'zero','validation')
    # Worker processes were created before CUDA initialization.
    # Train sequentially in this process; independent validation jobs overlap.
    jobs={seed:train_one(seed,pool) for seed in (17,29,41)}
    initial=collect(valid0)
    validation={};chosen={}
    for seed,steps in jobs.items():
        rows={0:initial,**{k:collect(job) for k,job in steps.items()}}
        validation[seed]=rows
        chosen[seed]=min(rows,key=lambda k:rows[k]['mean']['rmse'])
        print(seed,'validation',[(k,v['mean']['rmse']) for k,v in rows.items()],flush=True)
    (dest/'validation.json').write_text(json.dumps(dict(scores=validation,chosen=chosen),indent=2))
    tests={'zero':schedule(pool,baseline,'zero','test')}
    for seed,step in chosen.items():
        if step:
            net=build()
            net.load_state_dict(torch.load(dest/f'{seed}_{step}.pt',map_location='cpu',weights_only=True))
            tests[seed]=schedule(pool,net,f'best_{seed}','test')
    results={k:collect(job) for k,job in tests.items()}
    for seed,step in chosen.items():
        if not step:results[seed]=results['zero']
    (dest/'test.json').write_text(json.dumps(results,indent=2))
    print('complete',{k:v['mean'] for k,v in results.items()},flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    bank=sys.argv[1];assert bank in ('cvct','nclt')
    continuous="--continuous" in sys.argv[4:]
    robot=bank=='nclt'
    root=Path(sys.argv[2]);dest=Path(sys.argv[3])/bank;dest.mkdir(parents=True)
    if robot:
        R=setup(root)
        days=[tr.load(d) for d in tr.splits['train']]
    else:s,(train,val,test),_=dataset(bank)
    with mp.get_context('fork').Pool(9 if robot else 4) as pool:go(pool)

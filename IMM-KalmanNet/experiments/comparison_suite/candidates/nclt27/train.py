"""Date-balanced GPU TBPTT. Independent models share only batched EKF kernels."""
import sys,time,json,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from candidates.imm_ekf.neural import Policy,history,constants,forward,tensor
from candidates.imm_ekf.train import score
from candidates.imm_ekf.filter import wrap
from .speed import cfg
from .timing import TimingPolicy,timing_history

SEEDS=(17,29,41)
ARMS=('full','gyro','gps','pi')
class Group(torch.nn.ModuleList):
    def forward(self,x,pi,hidden,stream):
        hs=[None]*len(self) if hidden is None else hidden.chunk(len(self),1)
        results=[net(a,pi,h,True) for net,a,h in zip(self,x.chunk(len(self)),hs)]
        f,p,k,h=zip(*results)
        return torch.cat(f),torch.cat(p),torch.stack(k),torch.cat(h,1)

def load(d):
    r=np.load(src/(d+'.npz'))
    m=r['measure']
    m[:,0]*=abs(coef)
    m[:,2]=wrap(m[:,2]+np.angle(coef))
    m[1:,1]=r['interval_gyro']
    g=r['y']+offset
    stale=r['stale'] if 'stale' in r else np.zeros(len(g),bool)
    starts=np.flatnonzero(np.isfinite(g[:-320]).all(1)&(np.convolve(stale.astype(int),np.ones(321),'valid')==0))
    assert len(starts) and np.isfinite(g[0]).all()
    if d not in splits['train']:assert not stale.any()
    return (m,g,r['z'],r['ref']),starts

def evaluate(args):
    d,state=args
    net=(TimingPolicy if state and 'event_head.weight' in state else Policy)('full')
    if state:net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
    return score(load(d)[0],net,cpu_base,cfg)

def sample(days,rng,features=history):
    rows=[]
    for (m,g,t,h),valid in days:
        j=rng.choice(valid)
        a,b=m[5*j:5*j+1601],g[j:j+321]
        rows.append((tensor(a),tensor(b),tensor(t[j:j+321]),features(a,b)))
    return [torch.stack(v) for v in zip(*rows)]

def main(dest,pool,timing=False):
    dest.mkdir(exist_ok=False)
    print(torch.cuda.get_device_name(),cfg,flush=True)
    factory,features=(TimingPolicy,timing_history) if timing else (Policy,history)
    (dest/'features.txt').write_text(features.__name__+'\n')
    days=[load(d) for d in splits['train']]
    base=tuple(v.cuda() for v in cpu_base)
    nets=Group()
    names=[]
    for arm in ARMS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            nets.append(factory(arm))
            names.append(f'{arm}_{seed}')
    nets.cuda()
    opt=torch.optim.Adam(nets.parameters(),lr=.002)
    rng=[np.random.default_rng(s+1000) for s in SEEDS]
    n=len(nets)
    best=np.full(n,np.inf);anchor=best.copy();last=np.zeros(n,int);active=np.ones(n,bool)
    chosen={};start=time.time()
    for step in range(1001):
        if step:
            i=(step-1)%20*16
            if not i:
                batches=[sample(days,r,features) for r in rng]
                M,Y,T,X=[torch.cat(items*len(ARMS)).cuda() for items in zip(*batches)]
                carry=None
            est,_,kl,f,carry,_=forward(M[:,5*i:5*i+81],Y[:,i:i+17],X[:,5*i:5*i+81],nets,base,carry,True)
            err=est[:,3:,:2]-T[:,i+4:i+17]
            loss=err.square().sum(-1).reshape(n,-1).mean(1)/base[4].trace()+.25*kl+.002*f.log().square().reshape(n,-1).mean(1)
            opt.zero_grad();loss.sum().backward()
            for a,net in zip(active,nets):
                if a:torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                else:net.zero_grad(set_to_none=True)
            opt.step()
            if step==1 or step%20==0:
                print(step,est.device,next(nets.parameters()).grad.device,round(time.time()-start,1),loss.detach().tolist(),flush=True)
        if step%60 and step!=1000:continue
        ids=np.flatnonzero(active).tolist()
        snapshots=[{k:v.detach().cpu().numpy() for k,v in nets[j].state_dict().items()} for j in ids]
        jobs=[(d,s) for s in (snapshots if step else [None]) for d in splits['validation']]
        metrics=pool.map(evaluate,jobs,chunksize=1)
        if not step:metrics*=n
        for l,j in enumerate(ids):
            result=metrics[l*2:l*2+2]
            val=float(np.mean([v['rmse'] for v in result]))
            name=names[j]
            if val<best[j]:
                best[j]=val;chosen[name]=step
                torch.save(nets[j].state_dict(),dest/(name+'.pt'))
            if best[j]<.999*anchor[j]:last[j]=step;anchor[j]=best[j]
            if step>=300 and step-last[j]>=240:active[j]=False
            with (dest/'validation.jsonl').open('a') as log:
                print(json.dumps(dict(step=step,name=name,mean=val,dates=result,best=chosen[name],active=bool(active[j]))),file=log)
        print('validation',step,best,chosen,flush=True)
        if not active.any():break
    states=[None]+[{k:v.numpy() for k,v in torch.load(dest/(name+'.pt'),map_location='cpu',weights_only=True).items()} for name in names]
    results=pool.map(evaluate,[(d,s) for s in states for d in splits['test']],chunksize=1)
    report={}
    for j,name in enumerate(['IMM-EKF']+names):
        dates=results[j*3:j*3+3]
        report[name]=dict(step=chosen.get(name,0),mean=float(np.mean([r['rmse'] for r in dates])),dates=dict(zip(splits['test'],dates)))
    (dest/'test.json').write_text(json.dumps(report,indent=2))
    print('complete',{k:v['mean'] for k,v in report.items()},flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('src',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--timing',action='store_true')
    args=parser.parse_args()
    src,dest=args.src,args.dest
    splits=json.loads((src/'split.json').read_text())
    fit=np.load(src/'fit.npz')
    coef,offset=fit['coef'],fit['offset']
    torch.set_num_threads(1)
    cpu_base=constants(fit['R'],cfg)
    # Linux workers start before CUDA initialization and only run the NumPy filter.
    with mp.get_context('fork').Pool(14) as pool:main(dest,pool,args.timing)

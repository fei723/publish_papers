"""V3 long continuous windows. Same model, independent seed optimizers."""
from pathlib import Path
import json,sys,time,multiprocessing as mp
import numpy as np
import torch
from torch import nn
from . import pilot as p
from .model import V3,plane,tensor

SEEDS=(17,29,41)
CAP=1000
EVERY=100
PATIENCE=300
MINIMUM=300
THRESHOLD=.001
LENGTH=1600
CV_STEPS=2480
TRUNC_NCLT,TRUNC_CV=16,62

class Multi(nn.Module):
    """Disjoint parameters and disjoint data for the three GPU seeds."""
    def __init__(self,layers):
        super().__init__()
        self.layers=nn.ModuleList(layers)
    def forward(self,*args):
        return torch.cat([layer(*items) for layer,items in zip(self.layers,zip(*(a.chunk(len(self.layers)) for a in args)))])
def grouped(nets):
    for model in nets:model.cuda()
    net=p.build(legacy_f3=nets[0].legacy_f3)
    for key in ('gru','head','rhead'):
        setattr(net,key,Multi([getattr(m,key) for m in nets]))
    return net.cuda()

def training_days():
    days=[]
    for date in p.tr.splits['train']:
        data=p.tr.load(date)[0]
        with np.load(p.tr.src/(date+'.npz')) as r:
            bad=r['stale'] if 'stale' in r else np.zeros(len(data[1]),bool)
        seen=np.r_[0,np.cumsum(bad)]
        valid=np.flatnonzero(np.isfinite(data[1][:-LENGTH]).all(1)&(seen[LENGTH+1:]==seen[:-LENGTH-1]))
        if not len(valid):raise ValueError(date)
        days.append((data,valid))
    return days

def batch(rngs):
    if p.robot:
        rows=[(data,rng.choice(valid)) for rng in rngs for data,valid in days]
        m,y,t=[tensor(np.stack([data[k][stride*j:stride*(j+LENGTH)+1] for data,j in rows])).cuda()
               for k,stride in [(0,5),(1,1),(2,1)]]
    else:
        rng=rngs[0]
        rows=[(p.train[i],rng.integers(len(p.train[i][1])-CV_STEPS-1)) for i in rng.choice(len(p.train),12)]
        y,t=[tensor(np.stack([data[k][j:j+CV_STEPS+2] for data,j in rows])) for k in (1,2)]
        m=None
    return m,y,t

def objective(err,prior,scale):
    """Per-record RMS plus squared-bias-equivalent RMS over up to 4 chunks."""
    means=err.mean(1)
    rolling=torch.stack(prior+[means]).mean(0)
    rms=((err.square().sum(-1).mean(-1)+1e-6)/scale).sqrt()
    bias=((rolling.square().sum(-1)+1e-6)/scale).sqrt()
    return rms+.35*bias,(prior+[means.detach()])[-3:]

def stopped(values):
    anchor=float('inf');last=0
    for step,record in sorted(values.items()):
        value=record['mean']['rmse']
        if value<(1-THRESHOLD)*anchor:anchor=value;last=step
    return step>=MINIMUM and step-last>=PATIENCE

def dump(name,value):
    path=p.dest/(name+'.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)

def train(pool,seeds):
    nets=[]
    for seed in seeds:
        torch.manual_seed(seed)
        nets.append(p.build())
    model=grouped(nets) if p.robot else nets[0]
    opts=[torch.optim.Adam(net.parameters(),lr=.001) for net in nets]
    rngs=[np.random.default_rng(1000+seed) for seed in seeds]
    pending={0:[p.schedule(pool,nets[0],'zero','validation')]}
    history={s:{} for s in seeds};active=set(seeds);stop={}
    began=time.monotonic()
    length,span=(LENGTH,TRUNC_NCLT) if p.robot else (CV_STEPS,TRUNC_CV)
    if span<=6 or length%span:raise ValueError('invalid training horizon')
    cycle=length//span
    scale=float(p.R.trace() if p.robot else p.s.r.trace())
    def collect(k):
        ids,jobs=pending.pop(k)
        results=[p.collect(job) for job in jobs]
        if k==0:results*=len(ids)
        for sid,v in zip(ids,results):
            history[sid][k]=v
            print('validation',sid,k,v['mean']['rmse'],flush=True)
        dump('history',history)
    pending[0]=(seeds,pending[0])
    for step in range(1,CAP+1):
        j=(step-1)%cycle
        if j==0:
            M,Y,T=batch(rngs)
            carry=None;prior=[]
        i=j*span
        end=i+span
        if p.robot:
            x,_,reg,carry=model(Y[:,i:end+1],M[:,5*i:5*end+1],carry)
            err=x[:,:,:2]-T[:,i+1:end+1]
            if j==0:err=err[:,3:]
        else:
            x,_,reg,carry=model(Y[:,i+int(j>0):end+2],carry=carry)
            err=plane(x)[...,:2]-T[:,i+2:end+2]
            if j==0:err=err[:,6:]
        costs,prior=objective(err,prior,scale)
        loss=costs.reshape(len(seeds),-1).mean(1)
        model.zero_grad(set_to_none=True)
        (loss.sum()+.01*len(seeds)*reg).backward()
        for sid,net,opt in zip(seeds,nets,opts):
            if sid in active:
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        if step==1 or step%20==0:
            print('train',step,loss.detach().tolist(),round(time.monotonic()-began,1),flush=True)
        if step%EVERY:continue
        ids=sorted(active)
        pending[step]=(ids,[p.schedule(pool,nets[seeds.index(s)],f'{s}_{step}','validation') for s in ids])
        for k in sorted(pending):
            if k<step or step>=MINIMUM:collect(k)
        if step>=MINIMUM:
            for sid in ids:
                if stopped(history[sid]) or step==CAP:
                    active.remove(sid);stop[sid]=step
                    print('stop',sid,step,flush=True)
        if not active:break
    chosen={sid:min(rows,key=lambda k:rows[k]['mean']['rmse']) for sid,rows in history.items()}
    fitted={sid:min((k for k in rows if k),key=lambda k:rows[k]['mean']['rmse']) for sid,rows in history.items()}
    dump('validation',dict(scores=history,chosen=chosen,trained=fitted,stop=stop))
    tasks={'zero':p.schedule(pool,p.build(),'initial_test','test')}
    for sid,k in fitted.items():
        net=p.build(legacy_f3=nets[0].legacy_f3)
        net.load_state_dict(torch.load(p.dest/f'{sid}_{k}.pt',map_location='cpu',weights_only=True))
        tasks[sid]=p.schedule(pool,net,f'fit_{sid}','test')
    scores={s:p.collect(job) for s,job in tasks.items()}
    dump('after_fit',{s:dict(step=fitted[s],**scores[s]) for s in seeds})
    for sid,k in chosen.items():
        if k==0:scores[sid]=scores['zero']
    dump('test',scores)
    print('complete',chosen,{s:v['mean'] for s,v in scores.items()},flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    bank=sys.argv[1];assert bank in ('cvct','nclt')
    p.robot=bank=='nclt'
    if '--uniform' in sys.argv[4:]:
        if '--short' in sys.argv[4:]:raise ValueError('choose one protocol')
        LENGTH=CV_STEPS=256
        TRUNC_NCLT=TRUNC_CV=32
    elif '--short' in sys.argv[4:]:LENGTH,CV_STEPS=320,620
    seeds=SEEDS if p.robot else (int(sys.argv[4]),)
    p.dest=Path(sys.argv[3])/bank
    if not p.robot:p.dest=p.dest/str(seeds[0])
    p.dest.mkdir(parents=True)
    dump('protocol',dict(bank=bank,features="F1,F2,F4,prob,mask,gap",seeds=seeds,cap=CAP,every=EVERY,patience=PATIENCE,
         minimum=MINIMUM,threshold=THRESHOLD,length=LENGTH if p.robot else CV_STEPS,
         truncation=TRUNC_NCLT if p.robot else TRUNC_CV,loss='per-sequence normalized RMSE + .35 rolling bias RMS (4 chunks) + .01 residual penalty'))
    if p.robot:
        p.R=p.setup(Path(sys.argv[2]))
        days=training_days()
    else:p.s,(p.train,p.val,p.test),_=p.dataset(bank)
    with mp.get_context('fork').Pool(12 if p.robot else 2) as workers:train(workers,seeds)

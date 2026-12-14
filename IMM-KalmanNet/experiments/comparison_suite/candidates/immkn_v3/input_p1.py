"""Seed-17 paired masks; training and validation only. Reapply mask when loading a checkpoint."""
import sys,json,time,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from . import long_train as lt
from . import pilot as p
from .model import tensor,plane
from candidates.nclt27.controls import metrics

VAR=['A0_full','A1_noF1','A2_noF2','A3_noF3','A4_noF4','A5_noProb','A6_noGap','A7_sharedF3','B0_innovMask','B1_minimal']
def masked(net,tag):
    if not net.legacy_f3:raise ValueError("P1 requires legacy_f3=True")
    n=net.n
    a=2+2*n;b=a+4*n
    f1,f2,f3,f4,prob,mask,gap=range(7)
    slices=[slice(0,2),slice(2,a),slice(a,b),slice(b,b+4),slice(b+4,b+4+n),slice(-2,-1),slice(-1,None)]
    drop=[[],[f1],[f2],[f3],[f4],[prob],[gap],[],[f1,f3,f4,prob,gap],[f3,f4,prob,gap]][VAR.index(tag)]
    keep=net.pi.new_ones(8+7*n)
    for i in drop:keep[slices[i]]=0
    if tag==VAR[0]:return net
    net.gru.register_buffer('keep',keep,persistent=False)
    def hook(layer,args):
        x,h=args
        if tag==VAR[7]:
            w=x[:,slices[prob]].sinh()
            v=x[:,a:b].sinh().reshape(-1,n,4)
            shared=(w[:,:,None]*v).sum(1).asinh()
            return torch.cat((x[:,:a],shared,torch.zeros_like(x[:,a+4:b]),x[:,b:]),1),h
        return x*layer.keep,h
    net.gru.register_forward_pre_hook(hook)
    return net

@torch.no_grad()
def validate(tag,step,part):
    net=masked(p.build(legacy_f3=True),tag)
    net.load_state_dict(torch.load(p.dest/tag/f'{step}.pt',weights_only=True,map_location='cpu'))
    net.eval()
    if p.robot:
        (m,g,t,h),_=p.tr.load(part)
        x=net(tensor(g)[None],tensor(m)[None])[0][0].numpy()
        return metrics(np.vstack([np.zeros((1,7)),x]),g,t,h)
    y,t=[tensor(np.stack([r[i][:600] for r in p.val])) for i in (1,2)]
    x=net(y)[0]
    e=(plane(x)[...,:2]-t[:,2:]).square().sum(2).numpy()
    return dict(rmse=float(np.sqrt(e.mean(1)).mean()),per_track=np.sqrt(e.mean(1)).tolist())

def put(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False))
    tmp.replace(path)

def train(pool,tags):
    nets=[]
    for tag in tags:
        torch.manual_seed(17)
        nets.append(masked(p.build(legacy_f3=True),tag))
    model=lt.grouped(nets) if p.robot else nets[0]
    rngs=[np.random.default_rng(1017) for _ in nets]
    opts=[torch.optim.Adam(net.parameters(),lr=.001) for net in nets]
    scale=float(p.R.trace() if p.robot else p.s.r.trace())
    start=time.monotonic()
    for step in range(301):
        if step:
            j=(step-1)%8;i=j*32
            if not j:
                M,Y,T=lt.batch(rngs)
                carry=None;prior=[]
            if p.robot:
                x,_,reg,carry=model(Y[:,i:i+33],M[:,5*i:5*i+161],carry)
                err=x[:,:,:2]-T[:,i+1:i+33]
                if not j:err=err[:,3:]
            else:
                x,_,reg,carry=model(Y[:,i+int(j>0):i+34],carry=carry)
                err=plane(x)[...,:2]-T[:,i+2:i+34]
                if not j:err=err[:,6:]
            cost,prior=lt.objective(err,prior,scale)
            loss=cost.reshape(len(tags),-1).mean(1)
            model.zero_grad(set_to_none=True)
            (loss.sum()+.01*len(tags)*reg).backward()
            for opt,net in zip(opts,nets):
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            if step==1 or step%10==0:
                print('train',tags[0],step,round(time.monotonic()-start,1),loss.detach().tolist(),flush=True)
        if step%100:continue
        for tag,net in zip(tags,nets):
            torch.save(net.state_dict(),p.dest/tag/f'{step}.pt')
            if not step and tag!=VAR[0]:continue
            parts=p.tr.splits['validation'] if p.robot else ['validation']
            if pool:
                pending.append((tag,step,{d:pool.apply_async(validate,(tag,step,d)) for d in parts}))
            else:
                record(tag,step,{d:validate(tag,step,d) for d in parts})
        if pool:collect(False)
    if pool:collect(True)

def record(tag,step,records):
    v=float(np.mean([r['rmse'] for r in records.values()]))
    print('validation',tag,step,v,flush=True)
    put(p.dest/tag/f'{step}.json',dict(step=step,rmse=v,records=records))
def collect(block):
    for job in pending[:]:
        tag,k,tasks=job
        if block or all(t.ready() for t in tasks.values()):
            record(tag,k,{d:t.get() for d,t in tasks.items()})
            pending.remove(job)
def cv(tag):train(None,[tag])

if __name__=='__main__':
    torch.set_num_threads(1)
    bank,src,out=sys.argv[1:]
    assert bank in ('cvct','nclt')
    p.dest=Path(out)/bank
    p.dest.mkdir(parents=True)
    for tag in VAR:(p.dest/tag).mkdir()
    p.robot=bank=='nclt'
    lt.LENGTH=lt.CV_STEPS=256
    pending=[]
    put(p.dest/'protocol.json',dict(bank=bank,seed=17,variants=VAR,steps=300,every=100,length=256,truncation=32,lr=.001,validation_only=True,initial='shared step 0',dtype='float64',device='cuda' if p.robot else 'cpu'))
    if p.robot:
        p.R=p.setup(Path(src))
        lt.days=lt.training_days()
        print('days',len(lt.days),p.tr.splits['validation'],flush=True)
        with mp.get_context('fork').Pool(12) as pool:train(pool,VAR)
    else:
        p.s,(p.train,p.val,_),_=p.dataset('cvct')
        with mp.get_context('fork').Pool(len(VAR)) as pool:pool.map(cv,VAR)
    (p.dest/'done').touch()

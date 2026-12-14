from pathlib import Path
import json,sys,time,multiprocessing as mp
import numpy as np
import torch
from .single import Fusion
from .controls import metrics

def read(d):
    with np.load(folder/(d+'.npz')) as r:return {k:r[k] for k in r.files}

@torch.no_grad()
def evaluate(args):
    part,weights=args
    model=Fusion(method,R)
    model.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    model.eval()
    results={}
    for d in splits['test' if part=='test_trained' else part]:
        r=read(d)
        X=[torch.tensor(r[k][None],dtype=torch.float32) for k in ('x','A','g')]
        x=model(*X)[0][0].double().numpy()
        x=np.vstack([r['x'][0],x])
        if not np.isfinite(x).all() or abs(x).max()>1e8:return None
        results[d]=metrics(x,r['g'],r['t'],r['h'])
        if part.startswith('test'):np.savez_compressed(dest/(part+'_'+d+'.npz'),x=x)
    return dict(mean=float(np.mean([v['rmse'] for v in results.values()])),dates=results)

def snapshot(net):
    return {k:v.detach().cpu().numpy().copy() for k,v in net.state_dict().items()}

def train(pool):
    start=time.time()
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+1000)
    net=Fusion(method,R).cuda()
    groups=net.net.groups() if method=='split' else [list(net.parameters())]
    opts=[torch.optim.Adam(g,lr=1e-4) for g in groups]
    days=[read(d) for d in splits['train']]
    trained=best=anchor=float('inf');last=0;chosen=None
    for step in range(1001):
        if step:
            i=(step-1)%20*16
            if i==0:
                starts=[rng.choice(r['starts']) for r in days]
                X,A,G,T=[torch.tensor(np.stack([r[k][j:j+321] for r,j in zip(days,starts)]),device='cuda',dtype=torch.float32) for k in ('x','A','g','t')]
                carry=None
            group=(step-1)%len(groups)
            for j,params in enumerate(groups):
                for p in params:p.requires_grad_(group==j)
            net.zero_grad(set_to_none=True)
            est,carry=net(X[:,i:i+17],A[:,i:i+17],G[:,i:i+17],carry)
            loss=(est[:,3:,:2]-T[:,i+4:i+17]).square().sum(-1).mean()/float(R.trace())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(groups[group],1.,error_if_nonfinite=True)
            opts[group].step()
            if step==1 or not step%20:print('step',step,float(loss.detach()),round(time.time()-start,1),flush=True)
        if step%60 and step!=1000:continue
        result=pool.apply(evaluate,(('validation',snapshot(net)),))
        v=result['mean'] if result else float('inf')
        if step>0 and v<trained:
            trained=v; trained_step=step
            torch.save(net.state_dict(),dest/'trained.pt')
        if v<best:
            best=v;chosen=step;torch.save(net.state_dict(),dest/'best.pt')
        if best<.999*anchor:anchor=best;last=step
        row=dict(step=step,validation=result,chosen=chosen,seconds=time.time()-start)
        with (dest/'validation.jsonl').open('a') as log:print(json.dumps(row),file=log)
        print('val',step,v,chosen,flush=True)
        if step>=300 and step-last>=240:break
    if chosen is None:raise RuntimeError('No valid checkpoint')
    net.load_state_dict(torch.load(dest/'best.pt',weights_only=True))
    report=pool.apply(evaluate,(('test',snapshot(net)),))
    if report is None:raise RuntimeError('Test divergence')
    report.update(step=chosen,updates=step,validation=best)
    (dest/'test.json').write_text(json.dumps(report,indent=2))
    if np.isfinite(trained):
        net.load_state_dict(torch.load(dest/'trained.pt',weights_only=True))
        detail=pool.apply(evaluate,(('test_trained',snapshot(net)),))
        if detail is None:raise RuntimeError('Trained test divergence')
        detail.update(step=trained_step,updates=step,validation=trained)
        (dest/'trained.json').write_text(json.dumps(detail,indent=2))
    print('complete',report['mean'],flush=True)

if __name__=='__main__':
    root=Path(sys.argv[1]);method=sys.argv[2];seed=int(sys.argv[3])
    folder=root/'baselines';dest=folder/'paired'/f'{method}_{seed}';dest.mkdir(parents=True)
    splits=json.loads((root/'data/split.json').read_text())
    R=np.load(root/'data/fit.npz')['R']
    torch.set_num_threads(1)
    with mp.get_context('fork').Pool(1) as pool:train(pool)

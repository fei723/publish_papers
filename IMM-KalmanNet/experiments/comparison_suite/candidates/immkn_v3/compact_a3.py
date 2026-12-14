"""Export compact A3 checkpoints and verify against P1 validation (no test data scored)."""
import json,sys,multiprocessing as mp
from pathlib import Path
import torch,numpy as np
from .model import V3,plane,tensor
from .pilot import setup,tr,metrics,dataset
from .input_p1 import masked

@torch.no_grad()
def check(day):
    (m,g,t,h),_=tr.load(day)
    x=robot(tensor(g)[None],tensor(m)[None])[0][0].numpy()
    return metrics(np.vstack((np.zeros(7),x)),g,t,h)

def compact(src,out,**args):
    records=[json.loads((src/f'{k}.json').read_text()) for k in (100,200,300)]
    best=min(records,key=lambda r:r['rmse'])
    step=best['step']
    ref=masked(V3.from_weights(src/f'{step}.pt',**args),'A3_noF3')
    net=V3(**args)
    state=ref.state_dict()
    w=state['gru.weight_ih']
    left=2+2*net.n
    state['gru.weight_ih']=torch.cat((w[:,:left],w[:,left+4*net.n:]),1)
    net.load_state_dict(state)
    out.mkdir(parents=True,exist_ok=True)
    torch.save(net.state_dict(),out/f'17_{step}.pt')
    print(out, step, net.gru.input_size, sum(p.numel() for p in net.parameters()),flush=True)
    return net,ref,best

@torch.no_grad()
def parity(net,ref,g,m=None):
    a=net(g,m);b=ref(g,m)
    for i in range(3):torch.testing.assert_close(a[i],b[i],atol=1e-9,rtol=1e-9)
    assert len(a[3])==8 and len(b[3])==9
    torch.testing.assert_close(a[3],b[3][:7]+b[3][-1:],atol=1e-9,rtol=1e-9)

def report(folder,best,score):
    print(folder,'A3',best['rmse'],'compact',score,flush=True)
    np.testing.assert_allclose(score,best['rmse'],atol=1e-7,rtol=1e-8)
    (folder/'validation.json').write_text(json.dumps(dict(source='P1 A3_noF3 seed 17',trained={'17':best['step']},rmse=score,reference=best['rmse']),indent=2))

if __name__=='__main__':
    torch.set_num_threads(1)
    data,src,dest=map(Path,sys.argv[1:])
    r=setup(data)
    robot,old,best=compact(src/'nclt/A3_noF3',dest/'nclt',R=r)
    (m,g,_,_),_=tr.load(tr.splits['validation'][0])
    y=tensor(g[:65].copy())[None];y[:,4:25]=torch.nan
    parity(robot,old,y,tensor(m[:321])[None])
    with mp.get_context('fork').Pool(2) as pool:
        jobs=pool.map_async(check,tr.splits['validation'])
        s,(_,val,_),_=dataset('cvct')
        cv,old,record=compact(src/'cvct/A3_noF3',dest/'cvct/17',s=s)
        y,t=[tensor(np.stack([r[i][:600] for r in val])) for i in (1,2)]
        parity(cv,old,y)
        with torch.no_grad():
            err=(plane(cv(y)[0])[...,:2]-t[:,2:]).square().sum(2).numpy()
        report(dest/'cvct/17',record,float(np.sqrt(err.mean(1)).mean()))
        results=jobs.get()
    report(dest/'nclt',best,float(np.mean([r['rmse'] for r in results])))

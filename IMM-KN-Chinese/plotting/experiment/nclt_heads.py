"""From comparison_suite, run with PYTHONPATH=. and the repeat directory as argument."""
from fit import *
import csv,json
root=Path(sys.argv[1])
R=p.setup(root.parent/'nclt27_gpu')
days=p.tr.splits['test']
data=[p.tr.load(day)[0] for day in days]
def batch(i):
    n=max(len(a[i]) for a in data)
    return tensor(np.stack([np.pad(a[i],((0,n-len(a[i])),(0,0)),mode='edge') for a in data]))
inputs=batch(1),batch(0)
@torch.no_grad()
def evaluate(pair):
    s,key=pair
    net=V3.from_weights(root/'nclt'/f'fit_{s}.pt',R=R).eval()
    if key=='R':
        net.rhead.weight.zero_();net.rhead.bias.zero_()
    elif key in ('Q','Pi'):
        idx=slice(0,1) if key=='Q' else slice(1,None)
        net.head.weight[idx].zero_();net.head.bias[idx].zero_()
    x=net(*inputs)[0].numpy()
    rows=[]
    for day,z,(_,g,t,_) in zip(days,x,data):
        err=z[1:len(t)-1,:2]-t[2:]
        score=np.sqrt(np.mean((err**2).sum(1)))
        assert np.isfinite(score)
        if key=='full':
            ref=json.loads((root/'nclt/after_fit.json').read_text())[str(s)]['records'][day]['rmse']
            np.testing.assert_allclose(score,ref,atol=1e-7)
        rows.append((s,key,day,score))
    print(s,key,np.mean([r[-1] for r in rows]),flush=True)
    return rows
if __name__=='__main__':
    with mp.get_context('fork').Pool(12) as workers:
        results=workers.map(evaluate,[(s,k) for s in (17,29,41) for k in ['full','R','Q','Pi']])
    with (root/'nclt_heads.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['seed','disabled','date','rmse_m'])
        for rows in results:w.writerows(rows)

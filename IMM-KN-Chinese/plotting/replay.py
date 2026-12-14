"""Run in comparison_suite with PYTHONPATH=. and argument WORKSPACE/output."""
from candidates.immkn_v3 import input_p1 as a, pilot as p, long_train as lt
from candidates.immkn_v3.model import V3,plane,tensor
from candidates.immkn_v3.compact_a3 import compact
from common import load,BASE,observation
import numpy as np,torch,sys,json
from pathlib import Path
torch.set_num_threads(1)
out=Path(sys.argv[1]); root=out/'immkn_v3_noF3'; folder=root/'paper_runs'
folder.mkdir(exist_ok=True,parents=True)
task=sys.argv[2]
if task=='mujoco':
    p.robot=False
    p.s,train,val,_,_=load(task,BASE)
    def records(items,start,stride):
        return [(r['id'],observation(r,p.s,start+stride*i),r['x'][:,[0,2]]) for i,r in enumerate(items)]
    p.train=records(train,21000,1);p.val=records(val,31000,1)
    p.dest=folder/task;lt.CV_STEPS=256
    if not (p.dest/'A3_noF3/300.json').exists():
        (p.dest/'A3_noF3').mkdir(exist_ok=True,parents=True)
        a.train(None,['A3_noF3'])
    net,old,best=compact(p.dest/'A3_noF3',folder/'compact_mujoco',s=p.s)
    spec=p.s;rows=p.val
elif task=='cvct':
    spec,(_,rows,_),_=p.dataset('cvct')
    val=load('cvct',BASE)[2]
    net=V3.from_weights(root/'cvct/17/17_300.pt',spec)
else:
    R=p.setup(out/'nclt27_gpu')
    day=task
    (m,g,t,h),_=p.tr.load(day)
    net=V3.from_weights(root/'nclt/17_200.pt',R=R)
    expected=out/'immkn_v3_p1_seed17/nclt'
    with torch.no_grad():
        args=tensor(g)[None],tensor(m)[None]
        x,u=net(*args)[:2]
        z,v=V3(R=R)(*args)[:2]
        d=dict(t=np.arange(len(g))[2:],truth=t[2:],obs=g[2:],trained=x[0,1:,:2].numpy(),
          initial=z[0,1:,:2].numpy(),mu=u[0,1:].numpy(),mu0=v[0,1:].numpy())
        for key,orig in [('trained','A3_noF3/200'),('initial','A0_full/0')]:
            target=json.loads((expected/(orig+'.json')).read_text())['records'][day]['rmse']
            actual=np.sqrt(np.mean(((d[key]-d['truth'])**2).sum(-1)))
            np.testing.assert_allclose(actual,target,atol=1e-7)
            print(day,key,actual,flush=True)
        np.savez_compressed(folder/(day+'.npz'),**d)
    sys.exit()
with torch.no_grad():
    y,t=[tensor(np.stack([r[i][:600] for r in rows])) for i in (1,2)]
    x,u=net(y)[:2];z,v=V3(spec)(y)[:2]
    if task=='mujoco':torch.testing.assert_close(x,old(y)[0])
    d=dict(t=np.arange(2,y.shape[1])*(.1 if task=='mujoco' else 1),truth=t[:,2:].numpy(),obs=y[:,2:].numpy(),
          trained=plane(x)[...,:2].numpy(),initial=plane(z)[...,:2].numpy(),mu=u.numpy(),mu0=v.numpy(),
          mode=np.stack([r['mode'][2:600] for r in val]))
    for key in ['trained','initial']:
        scores=np.sqrt(((d[key]-d['truth'])**2).sum(-1).mean(1))
        print(task,key,scores.mean(),scores,flush=True)
        if key=='trained':np.testing.assert_allclose(scores.mean(),best['rmse'] if task=='mujoco' else 10.146520079171259)
    np.savez_compressed(folder/(task+'.npz'),**d)

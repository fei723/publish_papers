from export import *
import time
from lower.model import V3 as Relaxed
base=out/'nclt27_gpu'
R=p.setup(base)
dates=p.tr.splits['test']
src=base/'baselines'
def wait(root):
    while not (root/'validation.json').exists():time.sleep(3)
    return read(root/'validation.json')
@torch.no_grad()
def replay(args):
    method,s=args
    data=[p.tr.load(day)[0] for day in dates]
    root=D/'relaxed/nclt'/str(s or 17) if method.startswith('low') else D/'nclt'
    Model=Relaxed if method.startswith('low') else V3
    if s:
        k=wait(root)['trained'][str(s)]
        net=Model.from_weights(root/f'{s}_{k}.pt',R=R)
    else:net=Model(R=R)
    def pad(i):
        n=max(len(a[i]) for a in data)
        return tensor(np.stack([np.pad(a[i],((0,n-len(a[i])),(0,0)),mode='edge') for a in data]))
    X=net(pad(1),pad(0))[0].numpy()
    pred=[x[1:len(t)-1,:2] for x,(_,g,t,h) in zip(X,data)]
    np.savez(D/f'{method}{s}.npz',*pred)
    print(method,s,[score(method,s,day,0,x-a[2][2:])[6] for x,a,day in zip(pred,data,dates)],flush=True)
def report():
    rows=[];ex={}
    for i,day in enumerate(dates):
        (m,g,t,h),_=p.tr.load(day)
        miss=~np.isfinite(g[2:]).all(1)
        edges=np.diff(np.r_[0,miss,0])
        a,b=max(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)),key=lambda q:q[1]-q[0])
        ex[f'gap{i}']=np.array([a,b])
        ex[f'mask{i}']=miss
        for key,meth in [('IMM_calibrated','Calibrated'),('IMM_adaptive','Adaptive'),('IMM_mismatch','Mismatch'),('knet','knet'),('split','split'),('init','init'),('ours','ours'),('low','low'),('lowinit','lowinit')]:
            for s in (seeds if key in ['knet','split','ours','low'] else [0]):
                if key.startswith('IMM'):
                    x=np.load(src/f'{meth}_{day}.npz')['x'][2:,:2]
                    ref=read(src/f'{meth}_{day}.json')['rmse']
                elif key in ['knet','split']:
                    path=src/'paired'/f'{key}_{s}'
                    x=np.load(path/f'test_trained_{day}.npz')['x'][2:,:2]
                    ref=read(path/'trained.json')['dates'][day]['rmse']
                else:
                    x=np.load(D/f'{key}{s}.npz')[f'arr_{i}']
                    root=D/'relaxed/nclt'/str(s or 17) if key.startswith('low') else D/'nclt'
                    ref=read(root/'test.json')['zero']['records'][day]['rmse'] if not s else read(root/'after_fit.json')[str(s)]['records'][day]['rmse']
                err=x-t[2:]
                row=score(key,s or '',day,0,err)
                np.testing.assert_allclose(row[6],ref,rtol=1e-6)
                rows.append(row)
                ex[f'{key}{i}_{s}']=np.linalg.norm(err,axis=1)
    save('nclt',rows,**ex)
if __name__=='__main__':
    if len(sys.argv)>2:report()
    else:
        with mp.get_context('fork').Pool(8) as pool:pool.map(replay,[(k,0) for k in ['init','lowinit']]+[(k,s) for k in ['low','ours'] for s in seeds])

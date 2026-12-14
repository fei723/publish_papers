"""7-state NCLT benchmarks, GPS at 1 Hz, proprioceptive propagation at 5 Hz."""
from pathlib import Path
import json,sys,multiprocessing as mp
import numpy as np
from . import train as tr
from .speed import cfg
from candidates.imm_ekf.filter import BANK,MODES,H,I,propagate,wrap,run

def setup(root):
    tr.src=root/'data'
    tr.splits=json.loads((tr.src/'split.json').read_text())
    fit=np.load(tr.src/'fit.npz')
    tr.coef,tr.offset=fit['coef'],fit['offset']
    return fit['R']

def metrics(x,g,t,h):
    e=np.linalg.norm(x[2:,:2]-t[2:],axis=1)
    if not np.isfinite(e).all():raise FloatingPointError('diverged')
    miss=~np.isfinite(g[2:]).all(1)
    turn=(abs(wrap(np.diff(h)))[1:]>=np.deg2rad(10))&(np.linalg.norm(np.diff(t,axis=0),axis=1)[1:]>=.1)
    edges=np.diff(np.r_[0,miss,0])
    a,b=max(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)),key=lambda p:p[1]-p[0],default=(0,0))
    rms=lambda v:float(np.sqrt(np.mean(v**2))) if len(v) else None
    return dict(rmse=rms(e),turn=rms(e[turn]),missing=rms(e[miss]),long_gap=rms(e[a:b]),yaw=rms(np.rad2deg(wrap(x[2:,3]-h[2:]))))

def nominal(m,g,R):
    # Wheel/IMU-only CTRA EKF. Chain five Jacobians including local measurement updates.
    par=np.array([BANK['ctra']]);q=par[0,3:]
    Q=np.diag([cfg['q'],cfg['q'],q[0],.012,q[1],.00035,q[2]])**2
    U=np.diag([.075,cfg['gyro'],cfg['yaw']])**2
    P=np.diag([1.,1.,.15,.25,.12,.02,.4])**2
    P[:2,:2]=R
    v,w,h=m[0]
    x=np.array([[*g[0],v,h,w,0.,0.]])
    trace=[x[0].copy()];jac=[I];A=I
    for k in range(1,len(m)):
        x,F=propagate(x,par);F=F[0]
        P=F@P@F.T+Q
        n=2 if k%5 else 3
        D=H[:n];V=U[:n,:n]
        e=m[k,:n]-D@x[0]
        if n==3:e[2]=wrap(e[2])
        K=P@D.T@np.linalg.inv(D@P@D.T+V)
        J=I-K@D
        x[0]+=K@e;x[0,3]=wrap(x[0,3])
        P=J@P@J.T+K@V@K.T
        A=J@F@A
        if n==3:
            trace.append(x[0].copy());jac.append(A);A=I
    return np.array(trace),np.array(jac)

def worker(job):
    root,d,method=job
    R=setup(root)
    (m,g,t,h),starts=tr.load(d)
    dest=root/'baselines'
    if method=='nominal':
        x,A=nominal(m,g,R)
        np.savez(dest/(d+'.npz'),x=x,A=A,g=g,t=t,h=h,starts=starts)
        if d in tr.splits['train']:return
        method='DR'
    else:
        states,_=run(m,g,R,['ctra'] if method=='EKF' else MODES,cfg['q'],cfg['yaw'],gyro_std=cfg['gyro'],
                     adaptive=method=='Adaptive',mismatch=method=='Mismatch')
        x=states[::5]
    result=metrics(x,g,t,h)
    np.savez_compressed(dest/f'{method}_{d}.npz',x=x)
    (dest/f'{method}_{d}.json').write_text(json.dumps(result))
    print(method,d,result['rmse'],flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1]);setup(root)
    (root/'baselines').mkdir(exist_ok=True)
    jobs=[(root,d,'nominal') for d in sum(tr.splits.values(),[])]
    jobs.extend((root,d,u) for d in tr.splits['test'] for u in ('EKF','Calibrated','Adaptive','Mismatch'))
    with mp.get_context('fork').Pool(14) as pool:pool.map(worker,jobs,chunksize=1)

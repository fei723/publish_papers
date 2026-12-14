"""Fixed-lag RTS comparison on the same causally frozen robust weights."""
import numpy as np
import csv,sys
from pathlib import Path
from .raw import fit,xy,rmse
from .raw_filters import robust

def lagged(x,P,Q,delta,lags):
    G=P[:-1]@np.linalg.inv(P[:-1]+Q)
    pred=x[:-1]+delta
    sm=x.copy()
    for lag in range(1,max(lags)+1):
        sm[:-1]=x[:-1]+(G@(sm[1:]-pred)[...,None]).squeeze(-1)
        if lag in lags:yield lag,sm.copy()

def main(root):
    tr=np.load(root/'2012-01-08.npz')
    te=np.load(root/'2013-04-05.npz')
    _,R,_,models=fit(tr)
    y=te['gps'];m=te['mode'];z=te['z']
    Q=np.stack([q for _,q in models[1:]])[m]
    coef=np.stack([c for c,_ in models[1:]])[m]
    delta=xy((te['f']*coef).sum(1))
    x,sm,w,P=robust(y,delta,Q,R,return_cov=True)
    np.testing.assert_allclose(sm,te['regime_robust_smooth'])
    missing=~np.isfinite(y).all(1)
    bounds=np.diff(np.r_[0,missing,0])
    a,b=max(zip(np.flatnonzero(bounds==1),np.flatnonzero(bounds==-1)),key=lambda v:v[1]-v[0])
    with (root/'lag.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['lag_s','rmse','missing_rmse','longest_gap_rmse','longest_gap_end_error'])
        for name,estimate in [(0,x),*lagged(x,P,Q,delta,[1,5,10,30,60,120,300]),('full',sm)]:
            e=estimate-z
            writer.writerow([name,rmse(e[2:]),rmse(e[missing]),rmse(e[a:b]),np.linalg.norm(e[b-1])])
if __name__=='__main__':main(Path(sys.argv[1]))

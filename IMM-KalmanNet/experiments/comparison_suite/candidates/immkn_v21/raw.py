"""Read selected CSV members only. Causal controls at 50 Hz, 1 Hz GPS updates.
Reference is interpolated solely for training calibration and scoring.
"""
import sys,json,tarfile
from pathlib import Path
import numpy as np
from .raw_filters import robust,imm

def read(root,date,high_rate=False,audit=False):
    with tarfile.open(root/(date+'_sen.tar.gz'),'r:gz') as a:
        def sensor(name,cols):
            with a.extractfile(date+'/'+name+'.csv') as f:
                x=np.loadtxt(f,delimiter=',',usecols=cols)
            assert (np.diff(x[:,0])>=0).all()
            return x
        wheel=sensor('wheels',[0,1,2])
        yaw=sensor('ms25_euler',[0,3])
        imu=sensor('ms25',[0,9])
        gps=sensor('gps',[0,1,3,4])
    gt=np.loadtxt(root/('groundtruth_'+date+'.csv'),delimiter=',',usecols=(0,1,2))
    gt=gt[np.isfinite(gt).all(1)]
    gps=gps[(gps[:,1]>=3)&np.isfinite(gps).all(1)]
    begin=max(v[0,0] for v in (wheel,yaw,imu,gps,gt))
    end=min(v[-1,0] for v in (wheel,yaw,imu,gt))
    time=np.arange(begin,end,1000000)
    z=np.column_stack([np.interp(time,gt[:,0],gt[:,i]) for i in [1,2]])
    # FilterNet local projection radii. Fit one shared translation on train only.
    lat0,lon0=.738167915410646,-1.46098650670922
    a,b=6378135.,6356750.
    rad=np.hypot(a*np.cos(lat0),b*np.sin(lat0))
    gps_xy=np.c_[np.sin(gps[:,2]-lat0)*(a*b)**2/rad**3,
                 np.sin(gps[:,3]-lon0)*a*a/rad*np.cos(lat0)]
    ix=np.searchsorted(gps[:,0],time,side='right')-1
    age=(time-gps[ix,0])*1e-6
    y=gps_xy[ix].copy()
    y[age>=1]=np.nan
    assert np.all(np.diff(ix[age<1])>0)
    ticks=time[:-1,None]+np.arange(50)*20000
    stale=np.zeros(len(time),bool)
    peak=[]
    def causal(src):
        idx=np.searchsorted(src[:,0],ticks,side='right')-1
        assert idx.min()>=0
        delay=ticks-src[idx,0]
        peak.append(delay.max()*1e-6)
        if audit:stale[((ticks[delay>=300000]-time[0])//1000000).astype(int)]=True
        else:assert delay.max()<300000
        return src[idx,1:]
    w=causal(wheel); v=w.mean(-1)
    angle=causal(yaw)[...,0]; omega=causal(imu)[...,0]
    motion=v*np.exp(1j*angle)
    f=np.stack([motion.mean(1),(motion*omega).mean(1)],1)
    # Observable operating regimes, not ground-truth IMM classes.
    slow=np.abs(v).mean(1)<.1
    turn=np.abs(omega).mean(1)>=np.deg2rad(10)
    mode=np.where(slow,0,np.where(turn,2,1))
    extra={}
    if high_rate:
        # Latest available samples at each 200 ms boundary, no look-ahead.
        # Aggregate the preceding 200 ms using the same causal 50 Hz grid.
        extra["interval_gyro"]=omega.reshape(-1,10).mean(1)
        ticks=np.arange(time[0],time[-1]+1,200000)
        extra["measure"]=np.column_stack((causal(wheel).mean(-1),causal(imu)[:,0],causal(yaw)[:,0]))
    if audit:extra.update(stale=stale,peak=peak)
    return dict(time=time,y=y,z=z,f=f,mode=mode,v=v.mean(1),omega=omega.mean(1),
                sampled=motion[:,0],age=age,date=date,**extra)

def xy(c):return np.stack((c.real,c.imag),-1)

def fit(tr):
    y,z,f=tr['y'],tr['z'],tr['f']
    offset=np.nanmedian(z-y,axis=0)
    err=y+offset-z
    err=err[np.isfinite(err).all(1)]
    R=err.T@err/len(err)+np.eye(2)*1e-6
    dx,dy=np.diff(z,axis=0).T
    def one(mask):
        coef=np.linalg.lstsq(f[mask],(dx+1j*dy)[mask],rcond=None)[0]
        e=xy((dx+1j*dy)[mask]-f[mask]@coef)
        return coef,e.T@e/len(e)+np.eye(2)*1e-6
    m=tr["mode"]
    N=np.ones((3,3))
    np.add.at(N,(m[:-1],m[1:]),1)
    return offset,R,N/N.sum(1,keepdims=True),[one(np.ones(len(dx),bool))]+[one(tr['mode']==j) for j in range(3)]

def solve(y,shift,Q,R):
    """Filter and exact RTS smoother for fixed conditional Gaussian increments."""
    n=len(y);x=np.empty_like(y);P=np.empty((n,2,2))
    x[0]=y[0];P[0]=R
    I=np.eye(2)
    for k in range(1,n):
        x[k]=x[k-1]+shift[k-1];P[k]=P[k-1]+Q[k-1]
        if np.isfinite(y[k]).all():
            K=np.linalg.solve(P[k]+R,P[k]).T
            x[k]+=K@(y[k]-x[k])
            P[k]=(I-K)@P[k]@(I-K).T+K@R@K.T
    smooth=x.copy()
    for k in reversed(range(n-1)):
        smooth[k]+=P[k]@np.linalg.solve(P[k]+Q[k],smooth[k+1]-x[k]-shift[k])
    return x,smooth

def rmse(e):return float(np.sqrt((e**2).sum(1).mean()))

def evaluate(r,params,out):
    offset,R,Pi,models=params
    y=r['y']+offset;z=r['z'];m=r['mode']
    missing=~np.isfinite(y).all(1)
    def lengths(mask):
        edges=np.diff(np.r_[0,mask,0]);return np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
    stats=dict(seconds=len(m),valid_gps=int((~missing).sum()),max_gap=int(lengths(missing).max()),
               length=float(np.linalg.norm(np.diff(z,axis=0),axis=1).sum()),
               events=[dict(seconds=int((m==i).sum()),runs3=int((lengths(m==i)>=3).sum())) for i in range(3)],
               turns_by_sign=[int(((m==2)&(r['omega']*sign>0)).sum()) for sign in [-1,1]],
               switches=int(np.count_nonzero(np.diff(m))),gps_valid_rmse=rmse(y[~missing]-z[~missing]))
    tracks=dict(**r);tracks['gps']=y
    for tag in ['start','integral','calibrated','regime']:
        j=m+1 if tag=='regime' else np.zeros_like(m)
        Q=np.stack([p[1] for p in models])[j]
        c=np.stack([p[0] for p in models])[j]
        delta=xy((r['f']*c).sum(1))
        if tag=='start':delta=xy(r['sampled'])
        if tag=='integral':delta=xy(r['f'][:,0])
        online,offline=solve(y,delta,Q,R)
        tracks[tag]=online;tracks[tag+'_smooth']=offline
        e=delta-np.diff(z,axis=0)
        stats[tag]=dict(increment=rmse(e),increment_by_mode=[rmse(e[m==i]) for i in range(3)],
                        online=rmse((online-z)[2:]),offline=rmse((offline-z)[2:]),
                        online_missing=rmse((online-z)[missing]),offline_missing=rmse((offline-z)[missing]))
        if tag in ('calibrated','regime'):
            x,sm,weights=robust(y,delta,Q,R)
            tracks[tag+'_robust']=x;tracks[tag+'_robust_smooth']=sm;tracks[tag+'_weights']=weights
            stats[tag+'_robust']=dict(online=rmse((x-z)[2:]),offline=rmse((sm-z)[2:]),
                online_missing=rmse((x-z)[missing]),offline_missing=rmse((sm-z)[missing]),
                downweighted=int((weights<1).sum()))
    shifts=xy(r['f']@np.stack([p[0] for p in models[1:]]).T)
    for tag,evidence in [('imm',None),('gated',m)]:
        est,u=imm(y,shifts,np.stack([p[1] for p in models[1:]]),R,Pi,evidence)
        tracks[tag]=est;tracks[tag+'_mu']=u
        stats[tag]=dict(online=rmse((est-z)[2:]),online_missing=rmse((est-z)[missing]),
                        mean_prob=u.mean(0).tolist())
    np.savez_compressed(out/(r['date']+'.npz'),**tracks)
    return stats

def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    dates=['2012-01-08','2013-04-05']
    tr=read(root,dates[0]);params=fit(tr)
    summary=dict(training=dates[0],evaluation=dates[1],offset=params[0].tolist(),
                 R=params[1].tolist(),Pi=params[2].tolist(),coefs=[xy(c).tolist() for c,Q in params[3]])
    for r in [tr,read(root,dates[1])]:
        summary[r['date']]=evaluate(r,params,out)
    (out/'raw.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))

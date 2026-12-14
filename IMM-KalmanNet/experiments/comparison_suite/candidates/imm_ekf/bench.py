"""NCLT validation grid and full recording evaluation, training-only calibration."""
import sys,json
from pathlib import Path
import numpy as np
from candidates.immkn_v21.raw import read,fit,rmse
from .filter import run,MODES,wrap

def prepare(root,out):
    out.mkdir(parents=True,exist_ok=False)
    for name,date in [('train','2012-01-08'),('test','2013-04-05')]:
        r=read(root,date,True)
        if name=='train':
            cut=int(len(r['y'])*.75)
            start=np.flatnonzero(np.isfinite(r['y'][cut:]).all(1))[0]+cut
            data={k:r[k][:cut-int(k in ('f','mode'))] for k in ['y','z','f','mode']}
            off,R,_,models=fit(data)
            coef=models[0][0][0]
            np.savez(out/'fit.npz',offset=off,R=R,coef=coef,cut=cut,start=start)
        g=np.loadtxt(root/('groundtruth_'+date+'.csv'),delimiter=',',usecols=(0,6))
        g=g[np.isfinite(g).all(1)]
        ref=np.interp(r['time'],g[:,0],np.unwrap(g[:,1]))
        sensors=r['measure'].copy()
        sensors[:,0]*=abs(coef)
        sensors[:,2]=wrap(sensors[:,2]+np.angle(coef))
        np.savez_compressed(out/(name+'.npz'),measure=sensors,gyro=r['interval_gyro'],gps=r['y']+off,truth=r['z'],ref=ref)

def evaluate(out,method,phase,q,yaw,gyro=.038,avg=False,diagnostic=False):
    fitdata=np.load(out/'fit.npz')
    val=phase=='val'
    d=np.load(out/('train.npz' if val else 'test.npz'))
    j=int(fitdata['start']) if val else 0
    gps=d['gps'][j:];truth=d['truth'][j:];ref=d['ref'][j:]
    measure=d['measure'][5*j:]
    if avg:measure[1:,1]=d['gyro'][5*j:]
    x,u=run(measure,gps,fitdata['R'],MODES if method=='imm' else [method],q,yaw,gyro_std=gyro)
    tag=method+'_avg' if avg else method
    if diagnostic:tag+=f'_check_{gyro}'

    est=x[::5];e=est[2:,:2]-truth[2:]
    missing=~np.isfinite(gps[2:]).all(1)
    # Independent of IMU inputs. Exclude near-stationary rotation.
    moving=np.linalg.norm(np.diff(truth,axis=0),axis=1)[1:]>=.1
    turn=(abs(wrap(np.diff(ref)))[1:]>=np.deg2rad(10)) & moving
    res=dict(method=tag,gyro=gyro,q=q,yaw=yaw,rmse=rmse(e),turn=rmse(e[turn]),missing=rmse(e[missing]),
             yaw_deg=float(np.rad2deg(np.mean(wrap(est[2:,3]-ref[2:])**2)**.5)),
             turn_seconds=int(turn.sum()),peak=float(np.linalg.norm(e,axis=1).max()))
    if method=='imm':
        p=u[::5][2:]
        pred=p.argmax(1)==3
        res.update(ct_recall=float(pred[turn].mean()),ct_precision=float(turn[pred].mean()) if pred.any() else 0.,
                   ct_turn=float(p[turn,3].mean()),ct_other=float(p[moving&~turn,3].mean()),
                   counts=np.bincount(p.argmax(1),minlength=4).tolist())
    if val:
        (out/f'val_{tag}_{q}_{yaw}_{gyro}.json').write_text(json.dumps(res))
    else:
        np.savez_compressed(out/(tag+'_track.npz'),x=x,u=u,turn=turn)
        (out/(tag+'.json')).write_text(json.dumps(res,indent=2,allow_nan=False))
    print(phase,res,flush=True)

if __name__=='__main__':
    out=Path(sys.argv[1])
    if sys.argv[2]=='prepare':prepare(Path(sys.argv[3]),out)
    elif sys.argv[2]=='val':
        m=sys.argv[3]
        evaluate(out,m.removesuffix('_avg'),'val',*map(float,sys.argv[4:7]),avg=m.endswith('_avg'))
    elif sys.argv[2]=='check':
        evaluate(out,'imm','test',.035,.35,float(sys.argv[3]),bool(int(sys.argv[4])),True)
    elif sys.argv[2]=='test':
        m=sys.argv[3]
        rows=[r for p in sorted(out.glob('val_*.json')) if (r:=json.loads(p.read_text()))['method']==m]
        assert len(rows)==18
        best=min(rows,key=lambda r:r['rmse'])
        evaluate(out,m.removesuffix('_avg'),'test',best['q'],best['yaw'],best['gyro'],m.endswith('_avg'))

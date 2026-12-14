from candidates.immkn_v21.raw import read
from pathlib import Path
import concurrent.futures,sys,numpy as np,json,traceback
def extract(date):
    path=out/(date+'.npz')
    if path.exists():return
    try:
        r=read(root,date,True,audit=True)
        h=np.loadtxt(root/f'groundtruth_{date}.csv',delimiter=',',usecols=(0,6))
        h=h[np.isfinite(h).all(1)]
        ref=np.interp(r['time'],h[:,0],np.unwrap(h[:,1]))
        assert np.isfinite(r['measure']).all() and np.isfinite(r['interval_gyro']).all()
        np.savez(path,ref=ref,**r)
        print(date,r["peak"],r["stale"].sum(),len(ref),np.isnan(r['y'][:,0]).sum(),flush=True)
    except Exception:
        print(date,traceback.format_exc(),flush=True)
if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    splits={k:sorted(p.stem for p in Path('inputs/filternet_datasets_v1/processed/nclt_gps',k).glob('*.npz')) for k in ['train','validation','test']}
    dates=sum(splits.values(),[])
    assert list(map(len,splits.values()))==[22,2,3] and len(set(dates))==27
    with concurrent.futures.ProcessPoolExecutor(5) as pool:
        list(pool.map(extract,[d for d in dates if (root/f'{d}_sen.tar.gz').exists() and (root/f'groundtruth_{d}.csv').exists()]))
    tr=[np.load(out/(d+'.npz')) for d in splits['train']]
    err=np.concatenate([(r["y"]-r["z"])[~r["stale"]] if "stale" in r else r["y"]-r["z"] for r in tr])
    err=err[np.isfinite(err).all(1)]
    offset=-np.median(err,axis=0)
    err+=offset
    # Winsorize only the train calibration residuals. Raw observations stay intact.
    radius=np.linalg.norm(err,axis=1)
    cap=np.percentile(radius,95)
    err*=np.minimum(1.,cap/np.maximum(radius,1e-9))[:,None]
    R=err.T@err/len(err)+np.eye(2)*1e-6
    dx,dy=np.concatenate([np.diff(r['z'],axis=0) for r in tr]).T
    ok=np.concatenate([~r["stale"][:-1] if "stale" in r else np.ones(len(r["f"]),bool) for r in tr])
    coef=np.linalg.lstsq(np.concatenate([r['f'] for r in tr])[ok],(dx+1j*dy)[ok],rcond=None)[0][0]
    print(offset,R,coef,np.percentile(np.linalg.norm(err,axis=1),[50,95,99,100]))
    with (out/'modes.csv').open('w') as f:
        print('split,date,slow,steady,accel,turn,switches,gps_misses',file=f)
        for k,ds in splits.items():
            for d in ds:
                r=np.load(out/(d+'.npz'))
                v=np.linalg.norm(np.diff(r['z'],axis=0),axis=1)
                mode=np.select([v<.1,abs(np.diff(r['ref']))>=np.deg2rad(10),abs(np.diff(v,prepend=v[0]))>=.2],[0,3,2],1)
                print(k,d,*np.bincount(mode,minlength=4),np.count_nonzero(np.diff(mode)),np.isnan(r['y'][:,0]).sum(),sep=',',file=f)
    np.savez(out/'fit.npz',cap=cap,R=R,offset=offset,coef=coef)
    (out/'split.json').write_text(json.dumps(splits,indent=2))

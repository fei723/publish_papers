"""Predeclared covariance-scale grid. No test set in fitting or selection."""
from pathlib import Path
import sys,itertools,json,multiprocessing as mp
import numpy as np
from .controls import setup,tr,metrics,run,MODES,cfg

def empirical():
    counts=np.ones((4,4))
    for d in tr.splits['train']:
        with np.load(tr.src/(d+'.npz')) as r:
            speed=np.linalg.norm(np.diff(r['z'],axis=0),axis=1)
            modes=np.select([speed<.1,abs(np.diff(r['ref']))>=np.deg2rad(10),
                             abs(np.diff(speed,prepend=speed[0]))>=.2],[0,3,2],1)
            mask=np.ones(len(modes)-1,bool)
            if 'stale' in r:
                s=r['stale']
                mask=~(s[:-2]|s[1:-1]|s[2:])
            np.add.at(counts,(modes[:-1][mask],modes[1:][mask]),1)
    # Heuristic rate conversion from 1 s proxies to 200 ms. Not an exact matrix root.
    return .8*np.eye(4)+.2*counts/counts.sum(1,keepdims=True)

def evaluate(args):
    key,d=args
    method,q,r,p,init=key
    m,g,t,h=tr.load(d)[0]
    x,_=run(m,g,R,['ctra'] if method=='EKF' else MODES,cfg['q'],cfg['yaw'],gyro_std=cfg['gyro'],
            adaptive=method=='Adaptive',q_scale=q,gps_scale=r,transition=banks[p],initial_R=R if init=='fixed' else None)
    return key,d,metrics(x[::5],g,t,h)

def batch(keys,part):
    jobs=[(k,d) for k in dict.fromkeys(keys) for d in reversed(tr.splits[part])]
    results={k:{} for k in keys}
    with mp.get_context('fork').Pool(18) as pool, (dest/(part+'.jsonl')).open('x') as log:
        for k,d,v in pool.imap_unordered(evaluate,jobs,chunksize=1):
            results[k][d]=v
            print(json.dumps([k,d,v]),file=log,flush=True)
    return {k:dict(key=k,dates=v,mean={name:float(np.mean([v[d][name] for d in tr.splits[part]]))
                        for name in next(iter(v.values()))}) for k,v in results.items()}

def save(name,obj):
    (dest/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False))

def main():
    grid=[(m,q,r,p,'fixed') for m in ['IMM','Adaptive','EKF'] for q,r,p in itertools.product(
        [1.,.3,.1,3.],[1.,3.,10.,.3],['nominal'] if m=='EKF' else list(banks))]
    old=('IMM',.1,10.,'uniform','scaled')
    grid.append(old)
    save('protocol',dict(splits=tr.splits,grid=grid,empirical=banks['empirical'].tolist(),
        objective='date macro mean position RMSE, validation only, ties in grid order',fixed=cfg))
    val=batch(grid,'validation')
    save('grid',list(val.values()))
    picks={}
    for m in ['IMM','Adaptive','EKF']:
        for field in (['Q','R','joint'] if m=='EKF' else ['Q','R','Pi','joint']):
            ok=[k for k in grid if k[0]==m and k[4]=='fixed' and (field=='joint' or
                all(k[i]==v for i,v in enumerate([m,1.,1.,'nominal']) if i!={'Q':1,'R':2,'Pi':3}[field]))]
            picks[m+'_'+field]=min(ok,key=lambda k:val[k]['mean']['rmse'])
        picks[m+'_original']=(m,1.,1.,'nominal','fixed')
    for q,r,p in itertools.product([1.,.1],[1.,10.],['nominal','uniform']):
        picks[f'factor_{q}_{r}_{p}']=('IMM',q,r,p,'fixed')
    picks['old_mismatch']=old
    picks['Adaptive_shared']=('Adaptive',*picks['IMM_joint'][1:])
    save('frozen',picks)
    print('frozen',picks,flush=True)
    test=batch(list(picks.values()),'test')
    report={n:dict(validation=val[k]['mean']['rmse'],**test[k]) for n,k in picks.items()}
    for n,method in [('IMM_original','Calibrated'),('Adaptive_original','Adaptive'),('EKF_original','EKF'),('old_mismatch','Mismatch')]:
        for d,v in report[n]['dates'].items():
            prior=json.loads((root/'baselines'/f'{method}_{d}.json').read_text())
            for metric,value in v.items():np.testing.assert_allclose(value,prior[metric],rtol=1e-9)
    save('results',report)
    print('done',flush=True)

if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:])
    dest.mkdir(exist_ok=False)
    R=setup(root)
    banks={'nominal':None,'uniform':np.full((4,4),.25),'empirical':empirical()}
    main()

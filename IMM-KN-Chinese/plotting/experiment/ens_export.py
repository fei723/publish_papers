"""Run in current comparison_suite with PYTHONPATH=. and arguments RUN_DIR OUTPUT_DIR."""
from pathlib import Path
import numpy as np,sys,csv,json
from common import load,BASE,observation
src,dest=map(Path,sys.argv[1:]);dest.mkdir(exist_ok=True,parents=True)
audit=[]
for b in ['cvct','mujoco']:
    s,_,_,test,_=load(b,BASE)
    pairs=[(i,j) for i in range(len(test)) for j in range(1 if b=='cvct' else 3)]
    Y=np.stack([observation(test[i],s,81000+100*i+j) for i,j in pairs])
    T=np.stack([test[i]['x'][2:,[0,2]] for i,j in pairs])
    rows=[]
    for seed in (17,29,41):
        n=b+str(seed);a=np.load(src/(n+'.npz'))
        m=json.loads((src/(n+'.json')).read_text())
        np.testing.assert_allclose(m['validation'],m['original_validation'],rtol=1e-5)
        np.testing.assert_allclose(a['t'],T,rtol=0,atol=1e-9)
        np.testing.assert_allclose(a['y'],Y,rtol=0,atol=1e-9)
        e=a['x']-T
        assert np.isfinite(e).all()
        m['n']=len(e);audit.append(m)
        for err,(i,j) in zip(e,pairs):
            x,y=np.sqrt((err**2).mean(0))
            rows.append(['ensknets',seed,test[i]['id'],j,x,y,np.hypot(x,y),'',''])
        if seed==17:np.savez_compressed(dest/(b+'_ens.npz'),ensknets=a['x'][0])
    with (dest/(b+'_ens.csv')).open('w') as f:
        w=csv.writer(f);w.writerow('method seed record trial rmse_x_m rmse_y_m rmse_position_m switch_m other_m'.split());w.writerows(rows)
(dest/'ens_audit.json').write_text(json.dumps(audit,indent=2))

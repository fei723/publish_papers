"""Independent fixed-gain reference and consistency checks for seven-state controls."""
import sys,json
from pathlib import Path
import torch
import numpy as np
from .controls import metrics,setup,tr,run,cfg
from .single import Fusion

def fixed(x,A,g,R):
    delta=np.zeros(7);out=[x[0]]
    scale=np.sqrt(np.diag(R))
    for k in range(1,len(g)):
        delta=A[k]@delta
        if np.isfinite(g[k]).all():
            e=g[k]-x[k,:2]-delta[:2]
            delta[:2]+=.05*e/max(1,np.linalg.norm(e/scale)/2.5)
        out.append(x[k]+delta)
    return np.array(out)

def check(root):
    R=setup(root)
    folder=root/'baselines'
    reference=json.loads((root/'run/test.json').read_text())['IMM-EKF']['dates']
    for d in tr.splits['test']:
        r=np.load(folder/(d+'.npz'))
        x,A,g,t,h=[r[k] for k in ('x','A','g','t','h')]
        y=fixed(x,A,g,R)
        (folder/f'Fixed_{d}.json').write_text(json.dumps(metrics(y,g,t,h)))
        np.savez_compressed(folder/f'Fixed_{d}.npz',x=y)
        orig=json.loads((folder/f'Calibrated_{d}.json').read_text())
        for k,v in orig.items():np.testing.assert_allclose(v,reference[d][k],atol=1e-8)
        print(d,'fixed',metrics(y,g,t,h)['rmse'])
    assert set(sum(tr.splits.values(),[]))==set(p.stem for p in folder.glob('????-??-??.npz'))
    assert len(set(sum(tr.splits.values(),[])))==27
    for d in tr.splits['train']:
        r=np.load(folder/(d+'.npz'))
        assert np.isfinite(r['x']).all() and np.isfinite(r['A']).all() and len(r['starts'])
    d=tr.splits['validation'][0]
    r=np.load(folder/(d+'.npz'))
    x,A,g=[r[k][:81].copy() for k in ('x','A','g')]
    g[4:35]=np.nan
    y=fixed(x,A,g,R)
    inputs=[torch.tensor(z[None],dtype=torch.float32) for z in (x,A,g)]
    m=tr.load(d)[0][0][:401]
    dr=run(m,np.vstack([g[0],np.full_like(g[1:],np.nan)]),R,['ctra'],cfg['q'],cfg['yaw'],gyro_std=cfg['gyro'])[0]
    np.testing.assert_allclose(dr[::5],x,atol=1e-9)
    for key in ['knet','split']:
        model=Fusion(key,R)
        with torch.no_grad():
            est,_=model(*inputs)
            np.testing.assert_allclose(est[0],y[1:],atol=2e-4)
            for p in model.parameters():p.add_(torch.randn_like(p)*.001)
            a,_=model(*inputs)
            b,c=model(*(z[:,:17] for z in inputs))
            e,_=model(*(z[:,16:] for z in inputs),c)
            torch.testing.assert_close(a,torch.cat((b,e),1))
            inputs2=[z.clone() for z in inputs];inputs2[-1][:,45:]+=200.
            torch.testing.assert_close(a[:,:44],model(*inputs2)[0][:,:44])
        print(key,'initial gain, blackout, streaming, causality OK')
    print('dates, finite cache, DR, IMM-EKF parity OK')
if __name__=='__main__':check(Path(sys.argv[1]))

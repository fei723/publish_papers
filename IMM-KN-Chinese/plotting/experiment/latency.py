"""CPU single-stream inference benchmark. From comparison_suite:
PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 4 python latency.py /path/to/immkn_v3_repeat
"""
from pathlib import Path
import csv,sys,time,os,json,platform
import torch,numpy as np
from adapters.official import KalmanNet,SplitKalmanNet
from candidates.immkn_v3.model import V3,plane,update
from common import load,BASE,observation
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
D=Path(sys.argv[1]);archive=D.parent/'immkn_full_20261211'
dest=D/'timing';dest.mkdir(exist_ok=True)
keys=['IMM_calibrated','IMM_adaptive','knet','split','ours']
def stream(key,s,bank,seed,Y):
    if key in ['knet','split']:
        ck=torch.load(archive/f'training/{bank}/{key}/seed{seed}/weights.pt',weights_only=True,map_location='cpu')
        layer=KalmanNet if key=='knet' else SplitKalmanNet
        net=layer(s.a[ck['index']],s.h)
        net.load_state_dict({k.removeprefix('net.'):v for k,v in ck['state'].items()})
        net.double().eval()
        unit=float(np.sqrt(np.exp(np.log(np.diag(s.r)).mean())))
        offset=Y[:,0]
        x=(Y[:,1]-offset)/unit@net.H
        prev=prior=x;last=(Y[:,1]-offset)/unit
        if key=='knet':
            c=net.kernel;c.batch_size=1;c.device=Y.device
            for name in ['prior_Q','prior_Sigma','prior_S']:setattr(c,name,getattr(c,name).double())
            c.init_hidden_KNet()
        else:
            net.reset_hidden(1);prior=x@net.A.T;last=(Y[:,2]-offset)/unit
        def single(y):
            nonlocal x,prev,prior,last
            obs=(y-offset)/unit
            pred=x@net.A.T
            z=pred@net.H.T
            v=obs-z
            if key=='knet':
                c.m1x_posterior=x[...,None];c.m1x_posterior_previous=prev[...,None]
                c.m1x_prior_previous=prior[...,None];c.m1y=z[...,None];c.y_previous=last[...,None]
                c.step_KGain_est(obs[...,None]);K=c.KGain
            else:
                P,S=net.factors(prev-prior,v,x-prev,obs-last)
                K=P@net.H.T@S
            prev,prior,last=x,pred,obs
            x=pred+(K@v[...,None]).squeeze(-1)
            return (x@net.H.T)*unit+offset
        return single
    net=V3.from_weights(D/bank/str(seed)/f'fit_{seed}.pt',s).eval()
    x,P,u,B,h,last,gap,lag=net.start(Y,None)
    def multi(y):
        nonlocal x,P,u,B,h,last,gap,lag
        if key=='ours':
            d=net.head(h).tanh()
            pi=(net.pi.log()+d[:,1:].reshape(-1,net.n,net.n)).softmax(-1)
            Q=net.Q*d[:,0,None,None,None].exp()
            ref=plane(net.forecast(x,u))
        else:pi,Q=net.pi,net.Q
        joint=u[:,:,None]*pi
        u=joint.sum(1)
        w=joint/u[:,None]
        mixed=w.mT@x
        diff=x[:,:,None]-mixed[:,None]
        C=((P[:,:,None]+diff.unsqueeze(-1)*diff.unsqueeze(-2))*w[...,None,None]).sum(1)
        P=net.par@C@net.par.mT+Q
        x=(net.par@mixed.unsqueeze(-1)).squeeze(-1)
        ok=y.isfinite().all(-1)
        if key!='IMM_calibrated':
            v=torch.where(ok[:,None,None],y[:,None]-x@net.H.T,0.)
            hp=net.H@P@net.H.T
        if key=='ours':
            gap=gap+1
            obs=torch.where(ok[:,None],y,last)
            feat=torch.cat(((obs-last)/gap,v.flatten(1),lag,u,ok[:,None].double(),gap.log1p()),1)
            h=net.gru(torch.asinh(feat),h)
            a=(.5*net.r_log_scale(h,v,hp,u,B,ok)).exp()
            R=B*a[:,:,None]*a[:,None,:]
            last=obs;gap=torch.where(ok[:,None],0.,gap)
        else:R=B
        if ok.item():
            x,P,u=update(x,P,u,y,net.H,R,False)
            if key!='IMM_calibrated':
                emp=(u[...,None]*(v.square()-hp.diagonal(dim1=-2,dim2=-1))).sum(1)
                B=.98*B+.02*torch.diag_embed(emp.clamp(.1*net.R.diag(),10*net.R.diag()))
        fused=plane((u[:,None]@x).squeeze(1))
        if key=='ours':lag=fused-ref
        return fused[:,:2]
    return multi
@torch.inference_mode()
def main():
    torch.set_default_dtype(torch.float64)
    rows=[]
    for bank in ['cvct','mujoco']:
        s,_,_,test,_=load(bank,BASE)
        Y=torch.as_tensor(observation(test[0],s,81000),dtype=torch.float64)[None]
        assert torch.isfinite(Y).all()
        ys=Y[:,2:].unbind(1)
        for i,seed in enumerate([17,29,41]):
            for key in keys[i*2:]+keys[:i*2]:
                step=stream(key,s,bank,seed,Y)
                for y in ys[:100]:step(y)
                step=stream(key,s,bank,seed,Y)
                out=[];dt=[]
                for y in ys:
                    a=time.perf_counter_ns()
                    z=step(y)
                    elapsed=time.perf_counter_ns()-a
                    out.append(z);dt.append(elapsed)
                X=torch.cat(out).numpy()
                assert np.isfinite(X).all()
                if key=='ours':
                    est=V3.from_weights(D/bank/str(seed)/f'fit_{seed}.pt',s)(Y)[0]
                    expected=plane(est)[0,:,:2].numpy()
                else:
                    archseed=seed if key in ['split','knet'] else 17
                    path=archive/f'evaluation/nominal__{bank}__{key}__seed{archseed}/example.npz'
                    example=np.load(path)
                    np.testing.assert_allclose(Y[0].numpy(),example['observations'])
                    expected=example['estimate'][2:,[0,2]]
                delta=np.max(abs(X-expected))
                print(bank,seed,key,'max_abs_diff',delta,'mean_ms',np.mean(dt)/1e6,flush=True)
                assert delta<(0.05 if bank=='cvct' else .0001) if key in ['split','knet'] else delta<1e-5
                rows.extend((bank,key,seed,k,v) for k,v in enumerate(dt,2))
    with (dest/'steps.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['dataset','method','run','frame','ns']);w.writerows(rows)
    with (dest/'summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['dataset','method','n','mean_ms','p95_ms','max_ms','over_30Hz'])
        for bank in ['cvct','mujoco']:
            for key in keys:
                a=np.array([r[-1] for r in rows if r[:2]==(bank,key)])/1e6
                w.writerow([bank,key,len(a),a.mean(),np.percentile(a,95),a.max(),(a>1000/30).sum()])
    (dest/'environment.json').write_text(json.dumps(dict(cpu=next(l.split(':')[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),cores=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),torch=torch.__version__,python=platform.python_version(),precision='FP64',warmup=100),indent=2))
if __name__=='__main__':main()

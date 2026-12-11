"""Self-contained official-baseline pilot. Train/validation selection never reads test."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from common import ROOT,BASE,load,observation,trajectory_metrics
from adapters.official import KalmanNet,SplitKalmanNet
from training_objectives import split_state_loss,SPLIT_OBJECTIVE_VERSION
from revision.consistent_imm import Spec,filter_imm,spd
METHODS={'knet':KalmanNet,'split':SplitKalmanNet}

def dump(p,o):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def selected(kind):
    path=ROOT/'runs'/f'{kind}_selection.json'
    if path.exists():return json.loads(path.read_text())
    spec,tr,val,_,_=load(kind,BASE);scores=[]
    for i,A in enumerate(spec.a):
        cov=[]
        for rec in tr:
            e=rec['x'][1:]-rec['x'][:-1]@A.T;cov.append(np.cov(e.T))
        Q=spd(np.median(cov,axis=0))
        for scale in [.1,1.,10.]:
            ss=Spec(np.array([A]),spec.h,np.ones((1,1)),spd(Q*scale),spec.r,spec.position,spec.name)
            values=[]
            for j,rec in enumerate(val):
                short=dict(rec,x=rec['x'][:600]);y=observation(short,spec,71000+j);est=filter_imm(y,ss)[0];values.append(trajectory_metrics(short['x'][:,spec.position],est[:,spec.position],2)['rmse_position_m'])
            scores.append(dict(index=i,q_scale=scale,q=ss.q.tolist(),validation_rmse_m=float(np.mean(values))))
    best=min(scores,key=lambda s:s['validation_rmse_m']);result=dict(dataset=kind,A=spec.a[best['index']].tolist(),H=spec.h.tolist(),selected=best,grid=scores,selection='validation only, seed71000+i, first600frames');dump(path,result);return result

def normalized(y,x,H,pos):
    # Observed first-frame translation only; invert after inference. Never use true initial state.
    offset=np.zeros((len(y),1,H.shape[1]));offset[:,:,list(pos)]=(y[:,:1]@np.linalg.pinv(H).T)[:,:,list(pos)]
    return y-offset@H.T, None if x is None else x-offset,offset

def train(a):
    torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);spec,tr,val,_,_=load(a.dataset,BASE);sel=selected(a.dataset);A=np.array(sel['A']);H=spec.h;pos=list(spec.position);net=METHODS[a.method](A,H,'cuda');opts=[torch.optim.Adam(net.parameters(),lr=a.learning_rate,weight_decay=.0001)] if a.method=='knet' else [torch.optim.Adam(g,lr=a.learning_rate) for g in net.groups()];out=a.output_root/f'{a.dataset}_{a.method}_seed{a.seed}';out.mkdir(parents=True,exist_ok=False);history=[];started=time.time();best=float('inf');beststep=None;std=np.sqrt(np.diag(spec.r));denom=float(np.diag(spec.r)[np.argmax(abs(H[:,pos]),axis=0)].sum())
    def validate():
        net.eval();values=[]
        with torch.no_grad():
            for i,r in enumerate(val):
                short=dict(r,x=r['x'][:600]);y=observation(short,spec,31000+i);yn,_,off=normalized(y[None],None,H,pos);est=net.rollout(torch.tensor(yn,dtype=torch.float32,device='cuda')).cpu().numpy()[0]+off[0];v=trajectory_metrics(short['x'][:,pos],est[:,pos],2)['rmse_position_m'] if np.isfinite(est).all() else float('inf');values.append(v)
        return float(np.mean(values))
    def checkpoint(step,loss=None):
        nonlocal best,beststep
        try:v=validate()
        except (ValueError,FloatingPointError):v=float('inf')
        entry=dict(step=step,loss=loss,validation_rmse_m=v if np.isfinite(v) else None,seconds=time.time()-started);history.append(entry);print(a.dataset,a.method,entry,flush=True)
        if np.isfinite(v) and v<best:
            best=v;beststep=step;torch.save(dict(state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},method=a.method,training_objective=SPLIT_OBJECTIVE_VERSION if a.method=='split' else 'position_mse_v1',dataset=a.dataset,seed=a.seed,A=A,H=H,selected_step=step,validation_rmse_m=best,translation_centering='first noisy observation position only'),out/'weights.pt')
        dump(out/'training.json',dict(dataset=a.dataset,method=a.method,seed=a.seed,updates=a.steps,training_objective=SPLIT_OBJECTIVE_VERSION if a.method=='split' else 'position_mse_v1',learning_rate=a.learning_rate,best_step=beststep,history=history,normalization='subtract first observed position; losses divided by nominal position variance sum',seconds=time.time()-started))
    checkpoint(0)
    for step in range(a.steps):
        x=[]
        for i in rng.integers(0,len(tr),16):
            xx=tr[i]['x'];begin=int(rng.integers(0,len(xx)-64+1));x.append(xx[begin:begin+64])
        x=np.stack(x);ff=np.exp(rng.uniform(np.log(.16),np.log(4),(16,2)));factor=np.repeat(ff[:,0,None],64,axis=1);change=rng.random(16)<.5;factor[change,32:]=ff[change,1,None];y=x@H.T+rng.normal(size=(16,64,H.shape[0]))*std[None,None,:]*np.sqrt(factor)[:,:,None];yn,xn,_=normalized(y,x,H,pos);net.train();est=net.rollout(torch.tensor(yn,dtype=torch.float32,device='cuda'));target=torch.tensor(xn,dtype=torch.float32,device='cuda');err=est[:,8:][:,:,pos]
        loss=(err-target[:,8:][:,:,pos]).square().sum(-1).mean()/denom if a.method=='knet' else split_state_loss(est,target)/np.sqrt(denom)
        if not torch.isfinite(loss):
            dump(out/'FAILURE.json',dict(step=step+1,reason='nonfinite loss; unchanged official gain retained'));return
        opt=opts[step%len(opts)];opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),10)
        if not torch.isfinite(norm):
            dump(out/'FAILURE.json',dict(step=step+1,reason='nonfinite gradient; unchanged official equations retained'));return
        opt.step()
        if (step+1)%100==0 or step+1==a.steps:checkpoint(step+1,float(loss.detach()))
    (out/'COMPLETE').write_text('Training complete. Validation-only checkpoint.\n')

def evaluate(a):
    torch.set_num_threads(1);spec,_,_,test,_=load(a.dataset,BASE);out=a.output_root/f'{a.dataset}_{a.method}_seed{a.seed}';ck=torch.load(out/'weights.pt',map_location='cpu',weights_only=False);
    if a.method=='split' and ck.get('training_objective')!=SPLIT_OBJECTIVE_VERSION:raise ValueError('Obsolete position-only Split checkpoint; preserve archived scores and retrain into a new --output-root')
    net=METHODS[a.method](ck['A'],ck['H']);net.load_state_dict(ck['state']);net.eval();rows=[];examples={};start=time.time();pos=list(spec.position)
    with torch.no_grad():
        for i,r in enumerate(test):
            for trial in range(3 if a.dataset=='mujoco' else 1):
                y=observation(r,spec,81000+100*i+trial);yn,_,off=normalized(y[None],None,spec.h,pos);t=time.perf_counter();est=net.rollout(torch.tensor(yn,dtype=torch.float32)).numpy()[0]+off[0];seconds=time.perf_counter()-t
                try:metrics=trajectory_metrics(r['x'][:,pos],est[:,pos],2);failure=None
                except (ValueError,FloatingPointError):metrics={};failure='nonfinite estimate'
                rows.append(dict(trajectory_index=i,trial=trial,trajectory_sha256=hashlib.sha256(np.ascontiguousarray(r['x']).tobytes()).hexdigest(),seconds=seconds,metrics=metrics,failure=failure))
                if i==0 and trial==0:examples=dict(truth=r['x'],observations=y,estimate=est,position=np.array(pos))
            if (i+1)%10==0:print(a.dataset,a.method,'evaluated',i+1,flush=True)
    np.savez_compressed(out/'example.npz',**examples);dump(out/'evaluation.json',dict(dataset=a.dataset,method=a.method,seed=a.seed,selected_step=ck['selected_step'],phase='single-seed integration pilot',rows=rows,seconds=time.time()-start));(out/'EVALUATED').write_text('Complete; all test trajectories/trials retained.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['select','train','evaluate']);p.add_argument('--dataset',required=True,choices=['cvct','rml','mujoco']);p.add_argument('--method',choices=list(METHODS),default='knet');p.add_argument('--seed',type=int,default=17);p.add_argument('--steps',type=int,default=1000);p.add_argument('--learning-rate',type=float,default=.001);p.add_argument('--output-root',type=Path,default=ROOT/'runs');a=p.parse_args()
    if a.action=='select':print(json.dumps(selected(a.dataset)))
    elif a.action=='train':train(a)
    else:evaluate(a)

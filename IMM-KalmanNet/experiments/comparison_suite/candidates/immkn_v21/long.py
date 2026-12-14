"""Paired 64-frame clips; training-only teacher; validation-only selection."""
import sys,json,math,time
from pathlib import Path
import torch
import numpy as np
from .model import Filter,dataset,load,BASE
from .run import pack
from adapters.official import KalmanNet,SplitKalmanNet
from candidates.immkn_persist_v1.model import rollout,load_bundle

def main(root,bank,method,seed):
    torch.set_num_threads(1); torch.manual_seed(seed)
    dest=root/f'{bank}_{method}_{seed}'
    s,(train,val,test),_=dataset(bank)
    if bank=='cvct':
        val=[(i,y[:600],x[:600],b[:600]) for i,y,x,b in val]
    if method=='v2':
        hist=json.loads((dest/'finetune_log.json').read_text())
        assert hist[-1]['step']==1000
        net=load_bundle(dest/'finetuned.pt')
        chosen=min(hist,key=lambda h:h['validation_rmse_m'])['step']
    else:
        dest.mkdir(parents=True,exist_ok=False)
        if method in ('knet','split','scaled','warm'):
            net=(KalmanNet if method=='knet' else SplitKalmanNet)(s.a[0],s.h)
            if method=='warm':
                # Initialize both existing output heads to the nominal CV
                # steady-state factors. No inference-time gain constraints.
                A,H=s.a[0],s.h
                P=np.eye(len(A))
                for _ in range(200):
                    prior=A@P@A.T+s.q
                    inv=np.linalg.inv(H@prior@H.T+s.r)
                    P=prior-prior@H.T@inv@H@prior
                with torch.no_grad():
                    scale=s.r[0,0]
                    for layer,value in [(net.kernel.l2[-1],prior/scale),(net.kernel.l4[-1],inv*scale)]:
                        layer.weight.zero_()
                        layer.bias.copy_(torch.tensor(value.flatten()))
        else:
            net=Filter(s,'full')
    def forward(y,b):
        if method=='v2':
            result=rollout(y,s,net,True,True,include_covariance_context=net.protocol.get('include_covariance_context',False))
            return result['x'][:,2:,list(s.position)],result['u'][:,2:],0.
        if method in ('knet','split','scaled','warm'):
            scale=float(np.sqrt(s.r[0,0])) if method in ('scaled','warm') else 1.
            est=net.rollout(((y-y[:,:1])/scale).float())[:,2:,list(s.position)].double()*scale+y[:,:1]
            return est,None,0.
        return net(y,b,with_kl=True)
    @torch.no_grad()
    def score(rows,save=False):
        y,t,b=pack(rows)
        est,u,_=forward(y,b)
        errors=(est-t[:,2:]).square().sum(-1)
        detail=[]; tracks={}
        if bank=='cvct' and save: ref=load('cvct',BASE)[3]
        for i,(key,Y,_,_) in enumerate(rows):
            n=len(Y)-2
            e=errors[i,:n]
            rec=dict(id=str(key),rmse=float(e.mean().sqrt()))
            if save:
                tracks[f'p{i}']=est[i,:n].numpy()
                if u is not None:
                    tracks[f'u{i}']=u[i,:n].numpy()
                    rec['avg_mu']=tracks[f'u{i}'].mean(0).tolist()
                    rec['confidence']=float(u[i,:n].max(-1).values.mean())
                if bank=='cvct':
                    m=ref[i]['mode']
                    mask=np.convolve(np.r_[False,np.diff(m)!=0],[1,1,1])[:len(m)][2:]>0
                    if u is not None:rec['accuracy']=float(np.mean(tracks[f'u{i}'].argmax(-1)==m[2:]))
                else:mask=~np.isfinite(Y[2:]).all(1)
                rec['segment']=float(e[mask].mean().sqrt())
            detail.append(rec)
        if save:np.savez_compressed(dest/'tracks.npz',**tracks)
        return float(np.mean([r['rmse'] for r in detail])),detail
    if method!='v2':
        teacher=Filter(s,'cal')
        groups=net.groups() if method in ('split','scaled','warm') else [list(net.parameters())]
        lr={'warm':1e-4,'scaled':1e-4,'split':1e-4,'knet':1e-3}.get(method,.001)
        opts=[torch.optim.Adam(g,lr=lr) for g in groups]
        best=float('inf');hist=[];start=time.time()
        for step in range(-100,1001):
            if step==-100 or step==1:
                rng=np.random.default_rng(seed+(2000 if step<0 else 1000))
            ids=rng.choice(len(train),12,replace=True)
            rows=[]
            for i in ids:
                key,y,t,b=train[i]
                j=rng.integers(len(y)-64)
                while not np.isfinite(y[j]).all():j=rng.integers(len(y)-64)
                rows.append((key,y[j:j+64],t[j:j+64],b[j:j+64]))
            y,t,b=pack(rows)
            pred,_,kl=forward(y,b)
            target=teacher(y,b)[0] if step<0 else t[:,2:]
            loss=(pred[:,6:]-target[:,6:]).square().sum(-1).mean()/s.r.trace()
            if method=='kl':loss=loss+.25*kl
            if step!=0:
                idx=step%len(opts)
                opt=opts[idx]
                opt.param_groups[0]['lr']=lr*(1 if step<0 else .5*(1+math.cos(math.pi*step/1000)))
                net.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(groups[idx],1.,error_if_nonfinite=True)
                opt.step()
            if step>=0 and step%200==0:
                v,_=score(val)
                hist.append(dict(step=step,validation_rmse_m=v if np.isfinite(v) else None,
                                 loss=float(loss.detach()),seconds=time.time()-start))
                print(dest.name,hist[-1],flush=True)
                (dest/'history.json').write_text(json.dumps(hist,indent=2))
                if v<best:
                    best=v;chosen=step
                    torch.save(net.state_dict(),dest/'best.pt')
        if not np.isfinite(best):raise FloatingPointError('no finite validation checkpoint')
        net.load_state_dict(torch.load(dest/'best.pt',weights_only=True))
    avg,detail=score(test,True)
    if not np.isfinite(avg):raise FloatingPointError('test failure')
    result=dict(selected=chosen,mean=avg,records=detail)
    (dest/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(dest.name,avg,flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]))

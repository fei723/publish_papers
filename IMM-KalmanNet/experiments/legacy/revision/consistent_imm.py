"""Causal IMM with explicit probability and effective covariance constraints.

Q/P/S retain the original learned internal-parameter route. Revised networks use finite causal windows; hidden states reset inside each window.
Their outputs are proxy moments, not automatically calibrated physical moments.
"""
from dataclasses import dataclass
import numpy as np


def spd(a, floor=1e-8):
    a=np.asarray(a,float);a=(a+a.T)*.5
    if not np.isfinite(a).all():raise FloatingPointError('Nonfinite covariance')
    w,v=np.linalg.eigh(a)
    return (v*np.maximum(w,floor))@v.T


def joint_weights(raw,u):
    d=np.maximum(np.asarray(raw,float),1e-12)
    if d.shape!=(len(u),len(u)) or not np.isfinite(d).all():raise FloatingPointError('Invalid mixing matrix')
    return u[:,None]*(d/d.sum(axis=1,keepdims=True))


@dataclass
class Spec:
    a:np.ndarray
    h:np.ndarray
    transition:np.ndarray
    q:np.ndarray
    r:np.ndarray
    position:tuple
    name:str


class LegacyNets:
    """Read a frozen legacy bundle; no data loading or hidden-state carryover."""
    def __init__(self,nets,scales):self.nets=nets;self.scales=scales
    def __call__(self,key,vec):
        import torch
        if key[0] in ['P','S']:
            net=self.nets[key[0]][int(key[1:])];scale=self.scales[key[0]][int(key[1:])]
        else:net=self.nets[key];scale=self.scales[key]
        with torch.inference_mode():
            return net(torch.as_tensor(np.asarray(vec,dtype=np.float32))[None,None]).numpy().ravel().astype(float)*scale


def filter_imm(y,spec,predictor=None,learn_mix=False,learn_cov=False,adaptive=False,collect=False):
    """Every step reads y[k] and past states only; never a ground-truth array."""
    if predictor is not None and hasattr(predictor,"reset"):predictor.reset()
    features={};labels={}
    def record(key,feature,label):
        features.setdefault(key,[]).append(np.asarray(feature).copy());labels.setdefault(key,[]).append(np.asarray(label).ravel().copy())
    y=np.asarray(y,float);a=np.asarray(spec.a);h=spec.h;n,d,_=a.shape;m=h.shape[0];length=len(y)
    if y.shape!=(length,m) or length<3 or not np.isfinite(y).all():raise ValueError('Invalid observations')
    if (learn_mix or learn_cov) and predictor is None:raise ValueError('Missing network')
    x=np.zeros((length,d));x[:2]=y[:2]@np.linalg.pinv(h).T
    branch=np.tile(x[1],(n,1));previous=np.tile(x[0],(n,1));cov=np.tile(np.eye(d),(n,1,1));u_hist=np.full((length,n),1/n)
    fused_cov=np.tile(np.eye(d),(length,1,1));rbase=spd(spec.r);r_adapt=rbase.copy()
    corrections=dict(Q=0,P=0,S=0,R=0);min_eig=np.inf;max_joint_error=0.
    for k in range(2,length):
        u=u_hist[k-1]
        raw=predictor('mu',u).reshape(n,n) if learn_mix else np.asarray(spec.transition)
        joint=joint_weights(raw,u);prior=joint.sum(0);mix=joint/prior
        max_joint_error=max(max_joint_error,float(np.max(abs(joint.sum(1)-u))))
        mixed=mix.T@branch
        qfeat=x[k-1]-np.einsum('j,jab,b->a',u_hist[k-2],a,x[k-2])
        qr=predictor('Q',qfeat).reshape(d,d) if learn_cov else spec.q
        corrections['Q']+=int(np.linalg.eigvalsh((qr+qr.T)*.5).min()<1e-8)
        q=spd(qr)
        if collect:record("Q",qfeat,q);record("mu",u,joint)
        updated=[];updated_cov=[];likes=[];innovations=[];predicted_cov=[]
        for j in range(n):
            delta=branch-mixed[j]
            p0=np.einsum('i,iab->ab',mix[:,j],cov+delta[:,:,None]*delta[:,None,:])
            pf=np.r_[mixed[j]-previous[j],q.ravel()]
            if collect or getattr(predictor,'include_covariance_context',False):pf=np.r_[pf,p0.ravel()]
            pr=predictor(f'P{j}',pf).reshape(d,d) if learn_cov else a[j]@p0@a[j].T+q
            corrections['P']+=int(np.linalg.eigvalsh((pr+pr.T)*.5).min()<1e-8)
            pp=spd(pr)
            if collect:record(f"P{j}",pf,pp)
            pred=a[j]@mixed[j];v=y[k]-h@pred
            if learn_cov:
                sr=predictor(f'S{j}',np.r_[pp.ravel(),v,y[k]-y[k-1]]).reshape(m,m)
                corrections['S']+=int(np.linalg.eigvalsh((sr+sr.T)*.5).min()<1e-8)
                residual=(sr+sr.T)*.5-h@pp@h.T
                corrections['R']+=int(np.linalg.eigvalsh(residual).min()<1e-8)
                r=spd(residual)
            else:r=r_adapt if adaptive else rbase
            s=spd(h@pp@h.T+r)
            if collect:record(f"S{j}",np.r_[pp.ravel(),v,y[k]-y[k-1]],s)
            gain=np.linalg.solve(s,h@pp).T
            z=pred+gain@v;ik=np.eye(d)-gain@h
            pc=spd(ik@pp@ik.T+gain@r@gain.T)
            updated.append(z);updated_cov.append(pc);innovations.append(v);predicted_cov.append(h@pp@h.T)
            likes.append(-.5*(v@np.linalg.solve(s,v)+np.linalg.slogdet(s)[1]))
        logits=np.asarray(likes)+np.log(prior);weights=np.exp(logits-logits.max());weights/=weights.sum()
        previous=branch;branch=np.asarray(updated);cov=np.asarray(updated_cov);x[k]=weights@branch;u_hist[k]=weights
        diff=branch-x[k];fused_cov[k]=np.einsum('i,iab->ab',weights,cov+diff[:,:,None]*diff[:,None,:])
        min_eig=min(min_eig,float(np.linalg.eigvalsh(fused_cov[k]).min()))
        if adaptive:
            empirical=sum(w*(np.outer(v,v)-pc) for w,v,pc in zip(weights,innovations,predicted_cov))
            diag=np.clip(np.diag(empirical),np.diag(rbase)*.1,np.diag(rbase)*10)
            r_adapt=spd(.98*r_adapt+.02*np.diag(diag))
        if not np.isfinite(x[k]).all() or np.max(abs(x[k]))>1e10:raise FloatingPointError('Diverged')
    if collect:return {k:np.asarray(v) for k,v in features.items()},{k:np.asarray(v) for k,v in labels.items()}
    return x,u_hist,fused_cov,dict(covariance_projections=corrections,min_posterior_eigenvalue=min_eig,max_joint_marginal_error=max_joint_error,steps=length-2)

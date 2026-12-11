"""Causal EKF/IMM-EKF with masked measurements and retained divergence flags."""
import numpy as np
from .models import wrap


def spd(a):
    a=(a+a.swapaxes(-1,-2))/2;w,v=np.linalg.eigh(a)
    floor=np.maximum(1e-10,np.max(np.abs(w),axis=-1,keepdims=True)*1e-12)
    return (v*np.maximum(w,floor)[...,None,:])@v.swapaxes(-1,-2)


def run(model,y,controls,Q,R,method,seed=181000):
    B,T,m=y.shape;d=model.d;hypotheses=model.hypotheses if method.startswith('IMM') else [None];n=len(hypotheses)
    q=np.broadcast_to(Q,(B,d,d)).copy();rbase=np.broadcast_to(R,(B,m,m)).copy()
    transition=np.ones((B,1,1)) if n==1 else np.broadcast_to(np.eye(n)*.97+np.ones((n,n))*.01,(B,n,n)).copy()
    if method.endswith('mismatched'):
        for i in range(B):
            rng=np.random.default_rng(seed+i);q[i]*=10**rng.uniform(-1,1);rbase[i]*=10**rng.uniform(-1,1);transition[i]=rng.dirichlet(np.ones(n),size=n)
    r=rbase.copy();initial,P=model.init(y[:,0],None if controls is None else controls[:,0],rbase)
    branch=np.repeat(initial[:,None],n,axis=1);cov=np.repeat(P[:,None],n,axis=1);u=np.full((B,n),1/n)
    out=np.zeros((B,T,d));out[:,0]=initial;alive=np.ones(B,bool);failure_at=np.full(B,-1);prob=np.zeros((B,T,n));prob[:,0]=u
    for t in range(1,T):
        joint=u[:,:,None]*transition;prior=joint.sum(1);mix=joint/prior[:,None,:]
        mixed=np.einsum('bij,bid->bjd',mix,branch);delta=branch[:,:,None,:]-mixed[:,None]
        p0=np.einsum('bij,bijde->bjde',mix,cov[:,:,None]+delta[...,None]*delta[...,None,:])
        valid=np.isfinite(y[:,t]).all(-1);measurement=np.where(valid[:,None],y[:,t],0);states=[];covs=[];likes=[];innov=[];pcobs=[]
        for j,hyp in enumerate(hypotheses):
            with np.errstate(over='ignore',invalid='ignore'):
                pred,F=model.f(mixed[:,j],None if controls is None else controls[:,t],hyp)
                pp=F@p0[:,j]@F.swapaxes(-1,-2)+q
            bad=(~np.isfinite(pred).all(-1))|(~np.isfinite(pp).all(axis=(-1,-2)))|(np.max(abs(pred),axis=-1)>1e8)
            newly=bad&alive;failure_at[newly]=t;alive&=~bad
            pred[~alive]=0;pp[~alive]=np.eye(d);pp=spd(pp)
            yp,H=model.h(pred);v=model.residual(measurement,yp);hph=H@pp@H.swapaxes(-1,-2);S=spd(hph+r)
            K=np.linalg.solve(S,H@pp).swapaxes(-1,-2);state=pred+np.einsum('bij,bj->bi',K,v)
            IK=np.eye(d)-K@H;post=spd(IK@pp@IK.swapaxes(-1,-2)+K@r@K.swapaxes(-1,-2))
            ll=-.5*(np.einsum('bi,bi->b',v,np.linalg.solve(S,v[...,None])[...,0])+np.linalg.slogdet(S)[1])
            state[~valid]=pred[~valid];post[~valid]=pp[~valid];ll[~valid]=0
            states.append(state);covs.append(post);likes.append(ll);innov.append(v);pcobs.append(hph)
        logits=np.stack(likes,1)+np.log(np.maximum(prior,1e-300));logits-=logits.max(1,keepdims=True)
        u=np.exp(logits);u/=u.sum(1,keepdims=True);branch=np.stack(states,1);cov=np.stack(covs,1)
        out[:,t]=np.einsum('bj,bjd->bd',u,branch);prob[:,t]=u
        if method.endswith('adaptive'):
            v=np.stack(innov,1);pp=np.stack(pcobs,1);emp=np.einsum('bj,bjmn->bmn',u,v[...,None]*v[...,None,:]-pp)
            base=np.diagonal(rbase,axis1=-2,axis2=-1);diag=np.clip(np.diagonal(emp,axis1=-2,axis2=-1),.1*base,10*base)
            target=np.zeros_like(r);idx=np.arange(m);target[:,idx,idx]=diag;r=np.where(valid[:,None,None],spd(.98*r+.02*target),r)
        out[~alive,t]=np.nan
    return out,prob,failure_at

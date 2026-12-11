"""Batched causal EKF / IMM-EKF controls. Rho hypotheses are not motion labels."""
import numpy as np
from .model import propagate
from .data import positive


def correction(y, predicted, pp, r):
    # h(x)=x, but keep the innovation, Joseph covariance and likelihood explicit.
    innovation=y-predicted; s=positive(pp+r)
    gain=np.swapaxes(np.linalg.solve(s,np.swapaxes(pp,-1,-2)),-1,-2)
    updated=predicted+np.einsum('...ij,...j->...i',gain,innovation)
    identity=np.eye(3)-gain
    cov=positive(identity@pp@np.swapaxes(identity,-1,-2)+gain@r@np.swapaxes(gain,-1,-2))
    like=-.5*(np.einsum('...i,...i->...',innovation,np.linalg.solve(s,innovation[...,None])[...,0])+np.linalg.slogdet(s)[1])
    return updated,cov,like,innovation


def ekf(observations,spec):
    y=np.asarray(observations);B,T,_=y.shape;c=spec.config
    x=np.zeros_like(y);x[:,0]=y[:,0];p=np.broadcast_to(np.eye(3)*c['observation_variance'],(B,3,3)).copy()
    q=np.eye(3)*c['process_variance'];r=np.eye(3)*c['observation_variance']
    for k in range(1,T):
        pred,F=propagate(x[:,k-1],c['parameters'],c['dt'],c['truth_substeps'],True)
        pp=positive(F@p@np.swapaxes(F,-1,-2)+q)
        x[:,k],p,_,_=correction(y[:,k],pred,pp,r)
    return x,None


def imm_ekf(observations,spec,adaptive=False,mismatched=False):
    y=np.asarray(observations);B,T,_=y.shape;n=len(spec.parameters)
    branch=np.repeat(y[:,0,None,:],n,axis=1);cov=np.broadcast_to(spec.r,(B,n,3,3)).copy()
    q=np.broadcast_to(spec.q,(B,3,3)).copy();r0=np.broadcast_to(spec.r,(B,3,3)).copy()
    trans=np.broadcast_to(spec.transition,(B,n,n)).copy()
    if mismatched:
        for b in range(B):
            rng=np.random.default_rng(181000+b)
            q[b]*=10**rng.uniform(-1,1);r0[b]*=10**rng.uniform(-1,1)
            trans[b]=rng.dirichlet(np.ones(n),size=n)
        cov=np.repeat(r0[:,None],n,axis=1)
    r=r0.copy();u=np.full((B,n),1/n);x=np.zeros_like(y);x[:,0]=y[:,0];prob=np.zeros((B,T,n));prob[:,0]=u
    for k in range(1,T):
        joint=u[:,:,None]*trans;prior=joint.sum(axis=1);mix=joint/prior[:,None,:]
        mixed=np.einsum('bij,bid->bjd',mix,branch)
        delta=branch[:,:,None,:]-mixed[:,None,:,:]
        p0=np.einsum('bij,bijde->bjde',mix,cov[:,:,None,:,:]+delta[...,None]*delta[...,None,:])
        updates=[];postcov=[];likes=[];innov=[];obs_cov=[]
        for j in range(n):
            pred,F=spec.f(mixed[:,j],j,True);pp=positive(F@p0[:,j]@np.swapaxes(F,-1,-2)+q)
            state,pc,ll,v=correction(y[:,k],pred,pp,r)
            updates.append(state);postcov.append(pc);likes.append(ll);innov.append(v);obs_cov.append(pp)
        logits=np.stack(likes,axis=1)+np.log(np.maximum(prior,1e-300));logits-=logits.max(axis=1,keepdims=True)
        u=np.exp(logits);u/=u.sum(axis=1,keepdims=True);branch=np.stack(updates,axis=1);cov=np.stack(postcov,axis=1)
        x[:,k]=np.einsum('bj,bjd->bd',u,branch);prob[:,k]=u
        if adaptive:
            v=np.stack(innov,axis=1);pp=np.stack(obs_cov,axis=1)
            empirical=np.einsum('bj,bjde->bde',u,v[...,None]*v[...,None,:]-pp)
            base=np.diagonal(r0,axis1=-2,axis2=-1)
            diag=np.clip(np.diagonal(empirical,axis1=-2,axis2=-1),.1*base,10*base)
            target=np.zeros_like(r);idx=np.arange(3);target[:,idx,idx]=diag
            rate=spec.config['adaptive_R_rate'];r=positive((1-rate)*r+rate*target)
    if not np.isfinite(x).all():raise FloatingPointError('Nonfinite IMM-EKF estimate')
    return x,prob

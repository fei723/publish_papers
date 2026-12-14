"""Single and multi-regime baselines using only available observations."""
import numpy as np


def robust(y,delta,Q,R,cut=2.5,return_cov=False):
    # Online Huber innovation reweighting, frozen for subsequent RTS pass.
    n=len(y)
    x=np.empty_like(y);P=np.empty((n,2,2))
    x[0]=y[0];P[0]=R;I=np.eye(2)
    weights=np.ones(n)
    for k in range(1,n):
        x[k]=x[k-1]+delta[k-1];P[k]=P[k-1]+Q[k-1]
        if np.isfinite(y[k]).all():
            e=y[k]-x[k]
            dist=np.sqrt(e@np.linalg.solve(P[k]+R,e))
            weights[k]=min(1.,cut/max(dist,1e-12))
            r=R/weights[k]
            K=np.linalg.solve(P[k]+r,P[k]).T
            x[k]+=K@e
            P[k]=(I-K)@P[k]@(I-K).T+K@r@K.T
    smooth=x.copy()
    for k in reversed(range(n-1)):
        smooth[k]+=P[k]@np.linalg.solve(P[k]+Q[k],smooth[k+1]-x[k]-delta[k])
    if return_cov:return x,smooth,weights,P
    return x,smooth,weights


def imm(y,shifts,Q,R,Pi,mode=None,initial=None):
    """3 state hypotheses; optional sensor-conditioned prior before prediction.
    Shared robust R from mixed innovation. No smoothing or reference inputs.
    """
    x=np.tile(y[0],(3,1));P=np.tile(R if initial is None else initial,(3,1,1))
    u=np.ones(3)/3;out=[y[0]];probs=[u];I=np.eye(2)
    for k in range(1,len(y)):
        joint=u[:,None]*Pi
        prior=joint.sum(0)
        mix=joint/prior
        if mode is not None:
            prior*=.05+.85*(np.arange(3)==mode[k-1])
            prior/=prior.sum()
        mixed=mix.T@x
        dx=x[:,None]-mixed[None]
        P=((P[:,None]+dx[...,None]*dx[...,None,:])*mix[...,None,None]).sum(0)+Q
        x=mixed+shifts[k-1]
        if np.isfinite(y[k]).all():
            v=y[k]-x
            e=prior@v
            scale=np.sqrt(e@np.linalg.solve(np.einsum('i,ijk->jk',prior,P)+R,e))
            r=R*max(1.,scale/2.5)
            S=P+r
            inv=np.linalg.inv(S)
            K=P@inv
            x=x+(K@v[...,None]).squeeze(-1)
            P=(I-K)@P@(I-K).swapaxes(-1,-2)+K@r@K.swapaxes(-1,-2)
            logits=np.log(prior)-.5*(np.linalg.slogdet(S)[1]+np.einsum('ij,ijk,ik->i',v,inv,v))
            u=np.exp(logits-logits.max());u/=u.sum()
        else:u=prior
        out.append(u@x);probs.append(u)
    return np.asarray(out),np.asarray(probs)

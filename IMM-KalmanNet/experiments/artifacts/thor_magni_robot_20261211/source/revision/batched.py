"""Batched independent trajectories for offline evaluation, not an online latency claim."""
from collections import deque
import numpy as np
import torch
from revision.train_causal import Predictor


def positive(a):
    a=(a+np.swapaxes(a,-1,-2))*.5
    if not np.isfinite(a).all():raise FloatingPointError('Nonfinite batch covariance')
    w,v=np.linalg.eigh(a)
    return (v*np.maximum(w,1e-8)[...,None,:])@np.swapaxes(v,-1,-2)


class BatchPredictor(Predictor):
    def __init__(self,bundle,device='cuda:0'):
        super().__init__(bundle);self.device=device
        for net,e in self.entries.values():net.to(device)
    def __call__(self,key,feature):
        net,e=self.entries[key];q=self.buffers.setdefault(key,deque(maxlen=e['window']));q.append(np.asarray(feature))
        x=np.stack([q[0]]*(e['window']-len(q))+list(q),axis=1);x=(x-e['mean'])/e['std']
        with torch.inference_mode():return net(torch.as_tensor(x,dtype=torch.float32,device=self.device)).cpu().numpy().astype(float)*e['scale']


def filter_batch(observations,spec,predictor=None,learn_mix=False,learn_cov=False,adaptive=False,overrides=None):
    lengths=np.array([len(y) for y in observations]);b=len(lengths);length=int(lengths.max());a=spec.a;h=spec.h;n,d,_=a.shape;m=len(h)
    y=np.stack([np.pad(z,((0,length-len(z)),(0,0)),mode='edge') for z in observations]);x=np.zeros((b,length,d));x[:,:2]=y[:,:2]@np.linalg.pinv(h).T
    branch=np.repeat(x[:,1,None,:],n,axis=1);previous=np.repeat(x[:,0,None,:],n,axis=1);cov=np.tile(np.eye(d),(b,n,1,1));u=np.full((b,length,n),1/n);pcov=np.tile(np.eye(d),(b,length,1,1))
    overrides=overrides or {};qb=np.broadcast_to(overrides.get('q',spec.q),(b,d,d));rb=np.broadcast_to(overrides.get('r',spec.r),(b,m,m));pb=np.broadcast_to(overrides.get('transition',spec.transition),(b,n,n));radapt=rb.copy()
    counts=np.zeros((b,4),int);min_eig=np.full(b,np.inf);joint_error=np.zeros(b)
    if predictor is not None:predictor.reset()
    for k in range(2,length):
        active=k<lengths;weights=u[:,k-1];raw=predictor('mu',weights).reshape(b,n,n) if learn_mix else pb
        raw=np.maximum(raw,1e-12);joint=weights[:,:,None]*raw/raw.sum(2,keepdims=True);prior=joint.sum(1);mix=joint/prior[:,None,:]
        joint_error=np.maximum(joint_error,np.max(abs(joint.sum(2)-weights),axis=1));mixed=np.einsum('bij,bid->bjd',mix,branch)
        qfeature=x[:,k-1]-np.einsum('bn,nij,bj->bi',u[:,k-2],a,x[:,k-2]);qr=predictor('Q',qfeature).reshape(b,d,d) if learn_cov else qb
        counts[:,0]+=active*(np.linalg.eigvalsh((qr+qr.swapaxes(-1,-2))*.5).min(1)<1e-8);q=positive(qr)
        new=[];newcov=[];likes=[];innovations=[];projected=[]
        for j in range(n):
            delta=branch-mixed[:,j,None,:];p0=np.einsum('bi,biac->bac',mix[:,:,j],cov+delta[:,:,:,None]*delta[:,:,None,:])
            pf=np.concatenate([mixed[:,j]-previous[:,j],q.reshape(b,-1)],axis=1)
            if predictor is not None and predictor.include_covariance_context:pf=np.concatenate([pf,p0.reshape(b,-1)],axis=1)
            pr=predictor(f'P{j}',pf).reshape(b,d,d) if learn_cov else a[j]@p0@a[j].T+q
            counts[:,1]+=active*(np.linalg.eigvalsh((pr+pr.swapaxes(-1,-2))*.5).min(1)<1e-8);pp=positive(pr);pred=mixed[:,j]@a[j].T;v=y[:,k]-pred@h.T
            if learn_cov:
                sr=predictor(f'S{j}',np.concatenate([pp.reshape(b,-1),v,y[:,k]-y[:,k-1]],axis=1)).reshape(b,m,m)
                counts[:,2]+=active*(np.linalg.eigvalsh((sr+sr.swapaxes(-1,-2))*.5).min(1)<1e-8)
                residual=(sr+sr.swapaxes(-1,-2))*.5-h@pp@h.T;counts[:,3]+=active*(np.linalg.eigvalsh(residual).min(1)<1e-8);r=positive(residual)
            else:r=radapt if adaptive else rb
            ss=positive(h@pp@h.T+r);gain=np.linalg.solve(ss,h@pp).swapaxes(-1,-2);z=pred+(gain@v[:,:,None])[:,:,0];ik=np.eye(d)-gain@h;cp=positive(ik@pp@ik.swapaxes(-1,-2)+gain@r@gain.swapaxes(-1,-2))
            new.append(z);newcov.append(cp);innovations.append(v);projected.append(h@pp@h.T)
            likes.append(-.5*((v[:,:,None].swapaxes(-1,-2)@np.linalg.solve(ss,v[:,:,None]))[:,0,0]+np.linalg.slogdet(ss)[1]))
        logits=np.stack(likes,1)+np.log(prior);nextu=np.exp(logits-logits.max(1,keepdims=True));nextu/=nextu.sum(1,keepdims=True)
        previous=branch.copy();branch=np.where(active[:,None,None],np.stack(new,1),branch);cov=np.where(active[:,None,None,None],np.stack(newcov,1),cov)
        x[:,k]=np.where(active[:,None],np.einsum('bn,bnd->bd',nextu,branch),x[:,k-1]);u[:,k]=np.where(active[:,None],nextu,u[:,k-1])
        diff=branch-x[:,k,None,:];pcov[:,k]=np.einsum('bn,bnij->bij',u[:,k],cov+diff[:,:,:,None]*diff[:,:,None,:]);ev=np.linalg.eigvalsh(pcov[:,k]).min(1);min_eig=np.minimum(min_eig,np.where(active,ev,np.inf))
        if adaptive:
            empirical=sum(nextu[:,j,None,None]*(innovations[j][:,:,None]*innovations[j][:,None,:]-projected[j]) for j in range(n));diag=np.diagonal(empirical,axis1=1,axis2=2);diag=np.clip(diag,np.diag(spec.r)*.1,np.diag(spec.r)*10)
            update=np.zeros((b,m,m));update[:,np.arange(m),np.arange(m)]=diag;radapt=positive(.98*radapt+.02*update)
        if not np.isfinite(x[:,k]).all():raise FloatingPointError('Nonfinite batch state')
    diagnostic=[dict(covariance_projections=dict(zip(['Q','P','S','R'],map(int,counts[i]))),min_posterior_eigenvalue=float(min_eig[i]),max_joint_marginal_error=float(joint_error[i]),steps=int(lengths[i]-2)) for i in range(b)]
    return x,u,pcov,diagnostic

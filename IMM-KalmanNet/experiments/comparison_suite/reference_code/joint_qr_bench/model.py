"""General-size version of the zero-correction-consistent recurrent Q/R filter."""
import numpy as np
import torch
from torch import nn


class QRNet(nn.Module):
    def __init__(self,m,n,dynamic_indices,dynamic_scale):
        super().__init__();self.m=m;self.n=n;self.dynamic_indices=dynamic_indices;self.dynamic_scale=dynamic_scale;self.cell=nn.GRUCell(3*m+2+n,32);self.head=nn.Linear(32,1+m);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,f,h):
        h=self.cell(f.float().clamp(-20,20),h);raw=self.head(h);bound=raw.new_tensor([np.log(100)]+[np.log(20)]*self.m);return bound*torch.tanh(raw/bound),h


def rollout(y,spec,net):
    B,T,m=y.shape;dtype=y.dtype;device=y.device;n,d,_=spec.a.shape
    A=torch.as_tensor(spec.a,dtype=dtype,device=device);H=torch.as_tensor(spec.h,dtype=dtype,device=device);Q=torch.as_tensor(spec.q,dtype=dtype,device=device);r0=torch.as_tensor(np.diag(spec.r).copy(),dtype=dtype,device=device);P=torch.as_tensor(spec.transition,dtype=dtype,device=device);I=torch.eye(d,dtype=dtype,device=device);dyn=torch.tensor(net.dynamic_indices,device=device);scale=torch.as_tensor(net.dynamic_scale,dtype=dtype,device=device)
    first=y[:,:2]@torch.linalg.pinv(H).T;branch=first[:,1,None].expand(-1,n,-1).clone();cov=I.expand(B,n,d,d).clone();u=y.new_full((B,n),1/n);hidden=y.new_zeros((B,32)).float();xs=[first[:,0],first[:,1]];us=[u,u];cs=[I.expand(B,d,d),I.expand(B,d,d)];rs=[y.new_zeros(B,m),y.new_zeros(B,m)];qs=[y.new_zeros(B),y.new_zeros(B)]
    for k in range(2,T):
        joint=u[:,:,None]*P[None];prior=joint.sum(1);mix=joint/prior[:,None,:];mixed=torch.einsum('bij,bid->bjd',mix,branch);delta=branch[:,:,None]-mixed[:,None];p0=(mix[:,:,:,None,None]*(cov[:,:,None]+delta[:,:,:,:,None]*delta[:,:,:,None,:])).sum(1);app=A[None]@p0@A.transpose(-1,-2)[None];pred=(A[None]@mixed[:,:,:,None]).squeeze(-1);v=y[:,k,None]-(H@pred[:,:,:,None]).squeeze(-1)
        nominal=(prior[:,:,None]*(H@(app+Q[None,None])@H.T).diagonal(dim1=-2,dim2=-1)).sum(1);innov=(prior[:,:,None]*v).sum(1);f=torch.cat([innov/torch.sqrt(nominal+r0),(y[:,k]-y[:,k-1])/torch.sqrt(2*r0),xs[-1].index_select(-1,dyn)/scale,torch.log((nominal/r0).clamp_min(1e-8)),u],-1);logs,hidden=net(f,hidden);logs=logs.to(dtype);qscale=logs[:,0].exp();r=r0*logs[:,1:].exp();pp=app+qscale[:,None,None,None]*Q[None,None];s=H@pp@H.T+torch.diag_embed(r)[:,None]
        if m==2:
            aa=s[:,:,0,0];bb=s[:,:,0,1];cc=s[:,:,1,0];dd=s[:,:,1,1];det=(aa*dd-bb*cc).clamp_min(1e-18);inv=torch.stack([dd,-bb,-cc,aa],-1).reshape(B,n,m,m)/det[:,:,None,None];gain=pp@H.T@inv;quad=(v*(inv@v[:,:,:,None]).squeeze(-1)).sum(-1);logdet=torch.log(det)
        else:
            chol=torch.linalg.cholesky(s);gain=torch.cholesky_solve(H@pp,chol).transpose(-1,-2);quad=(v*torch.cholesky_solve(v[:,:,:,None],chol).squeeze(-1)).sum(-1);logdet=2*torch.log(chol.diagonal(dim1=-2,dim2=-1)).sum(-1)
        updated=pred+(gain@v[:,:,:,None]).squeeze(-1);ik=I-gain@H;cov=ik@pp@ik.transpose(-1,-2)+gain@torch.diag_embed(r)[:,None]@gain.transpose(-1,-2);cov=(cov+cov.transpose(-1,-2))*.5;u=torch.softmax(torch.log(prior.clamp_min(1e-30))-.5*(quad+logdet),-1);branch=updated;fused=(u[:,:,None]*branch).sum(1);spread=branch-fused[:,None];fc=(u[:,:,None,None]*(cov+spread[:,:,:,None]*spread[:,:,None,:])).sum(1);xs.append(fused);us.append(u);cs.append(fc);rs.append(logs[:,1:]);qs.append(logs[:,0])
    return torch.stack(xs,1),torch.stack(us,1),torch.stack(cs,1),torch.stack(rs,1),torch.stack(qs,1)

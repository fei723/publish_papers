"""Original KalmanNet core and equation-equivalent batched Split-KalmanNet adapter."""
import contextlib,importlib.util,os,sys
from types import SimpleNamespace
from pathlib import Path
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def working_directory(path):
    before=Path.cwd();os.chdir(path)
    try:yield
    finally:os.chdir(before)


def module(name,path):
    if name in sys.modules:return sys.modules[name]
    spec=importlib.util.spec_from_file_location(name,path);loaded=importlib.util.module_from_spec(spec);sys.modules[name]=loaded
    with working_directory(path.parent.parent if name=='official_split_dnn' else path.parent):spec.loader.exec_module(loaded)
    return loaded


class KalmanNet(nn.Module):
    def __init__(self,A,H,device='cpu'):
        super().__init__();self.register_buffer('A',torch.as_tensor(A,dtype=torch.float32));self.register_buffer('H',torch.as_tensor(H,dtype=torch.float32));d=self.A.shape[0];m=self.H.shape[0];core=module('official_tsp_knet',ROOT/'vendor/KalmanNet_TSP/KNet/KalmanNet_nn.py');self.kernel=core.KalmanNetNN()
        args=SimpleNamespace(use_cuda=str(device).startswith('cuda'),n_batch=1,in_mult_KNet=5,out_mult_KNet=40);system=SimpleNamespace(f=self.f,h=self.h,m=d,n=m,prior_Q=torch.eye(d),prior_Sigma=torch.zeros(d,d),prior_S=torch.eye(m));self.kernel.NNBuild(system,args);self.to(device)
    def f(self,x):return self.A@x
    def h(self,x):return self.H@x
    def rollout(self,y):
        B,T,_=y.shape;self.kernel.device=y.device;self.kernel.batch_size=B
        for name in ['prior_Q','prior_Sigma','prior_S']:setattr(self.kernel,name,getattr(self.kernel,name).to(y.device))
        self.kernel.init_hidden_KNet();initial=y[:,:2]@torch.linalg.pinv(self.H).T;self.kernel.InitSequence(initial[:,1,:,None],T);out=[initial[:,0],initial[:,1]]
        for k in range(2,T):out.append(self.kernel(y[:,k,:,None]).squeeze(-1))
        return torch.stack(out,1)


class SplitKalmanNet(nn.Module):
    def __init__(self,A,H,device='cpu'):
        super().__init__();self.register_buffer('A',torch.as_tensor(A,dtype=torch.float32));self.register_buffer('H',torch.as_tensor(H,dtype=torch.float32));d=self.A.shape[0];m=self.H.shape[0];core=module('official_split_dnn',ROOT/'vendor/Split-KalmanNet/GSSFiltering/dnn.py');self.kernel=core.DNN_SKalmanNet_GSS(d,m);self.register_buffer('h1_initial',self.kernel.hn1_init.clone());self.register_buffer('h2_initial',self.kernel.hn2_init.clone());self.to(device)
    def groups(self):return [list(self.kernel.l1.parameters())+list(self.kernel.GRU1.parameters())+list(self.kernel.l2.parameters()),list(self.kernel.l3.parameters())+list(self.kernel.GRU2.parameters())+list(self.kernel.l4.parameters())]
    def reset_hidden(self,B):self.h1=self.h1_initial.expand(-1,B,-1).contiguous();self.h2=self.h2_initial.expand(-1,B,-1).contiguous()
    def factors(self,state_inno,residual,diff_state,diff_obs):
        B=len(residual);d=self.A.shape[0];m=self.H.shape[0];J=self.H.reshape(1,-1).expand(B,-1);linearization_error=torch.zeros_like(residual);f1=torch.cat([state_inno,diff_state,linearization_error,J],-1);f2=torch.cat([residual,diff_obs,linearization_error,J],-1);z1=self.kernel.l1(f1)[None];out1,self.h1=self.kernel.GRU1(z1,self.h1);Pk=self.kernel.l2(out1).reshape(B,d,d);z2=self.kernel.l3(f2)[None];out2,self.h2=self.kernel.GRU2(z2,self.h2);Sk=self.kernel.l4(out2).reshape(B,m,m);return Pk,Sk
    def rollout(self,y):
        B,T,m=y.shape;self.reset_hidden(B);initial=y[:,:2]@torch.linalg.pinv(self.H).T;state=initial[:,1];previous_post=state.detach().clone();previous_pred=(self.A@state[:,:,None]).squeeze(-1).detach();previous_obs=y[:,2].detach().clone();out=[initial[:,0],initial[:,1]]
        for k in range(2,T):
            pred=(self.A@state[:,:,None]).squeeze(-1);residual=y[:,k]-(self.H@pred[:,:,None]).squeeze(-1);Pk,Sk=self.factors(previous_post-previous_pred,residual,state-previous_post,y[:,k]-previous_obs);gain=Pk@self.H.T@Sk;updated=pred+(gain@residual[:,:,None]).squeeze(-1);out.append(updated);previous_pred=pred.detach().clone();previous_post=state.detach().clone();previous_obs=y[:,k].detach().clone();state=updated.detach().clone()
        return torch.stack(out,1)

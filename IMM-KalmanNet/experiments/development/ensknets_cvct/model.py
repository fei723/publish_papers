"""CV/CT two-expert adaptation, distinct from original three-model radar setting."""
import torch
from torch import nn
from common import reference


def expert_rollout(net,y,unit):
    state=net.initial(y[:,1]);state=state._replace(covariance=net.eye.expand(len(y),-1,-1)/unit**2)
    x=[y[:,0]@torch.linalg.pinv(net.H).T,state.posterior];v=[torch.zeros_like(y[:,0]),torch.zeros_like(y[:,0])]
    s0=net.H@state.covariance@net.H.T+net.R;ss=[s0,s0]
    for t in range(2,y.shape[1]):
        xx,state,vv,s=net.step(y[:,t],state);x.append(xx);v.append(vv);ss.append(s)
    return torch.stack(x,1),torch.stack(v,1),torch.stack(ss,1)


class CVCTFusion(nn.Module):
    def __init__(self):
        super().__init__();self.corrector=reference.FusionBranch(8,8);self.classifier=reference.FusionBranch(2,2)
        for head in [self.corrector.output,self.classifier.output]:
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    def forward(self,experts,y):
        delta,_=self.corrector(experts.flatten(-2));delta=delta.reshape_as(experts)
        logits,_=self.classifier(y);prob=torch.softmax(logits,-1)
        return (prob[...,None]*(experts+delta)).sum(-2),logits


def objective(estimate,truth,logits,labels,baseline,burn=8):
    return (estimate[:,burn:]-truth[:,burn:]).square().sum(-1).mean()/baseline+ .1*torch.nn.functional.cross_entropy(logits[:,burn:].reshape(-1,2),labels[:,burn:].reshape(-1))/__import__('math').log(2)

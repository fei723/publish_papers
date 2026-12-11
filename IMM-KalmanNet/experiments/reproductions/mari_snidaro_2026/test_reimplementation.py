import importlib.util,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
# Unique module names avoid collisions with other benchmark model/data modules.
def load(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
md=load('mari_reproduction_model','model.py');data=load('mari_reproduction_data','data.py')
torch.set_num_threads(1)


def test_attention_printed_sign_and_sensitivity_are_explicit():
    v=torch.tensor([[[[1.,0.],[2.,0.],[3.,0.]]]])
    s=torch.eye(2).expand(1,1,3,2,2)
    pos,nis=md.innovation_attention(v,s,'paper_positive_nis')
    neg,_=md.innovation_attention(v,s,'negative_half_nis')
    torch.testing.assert_close(nis,torch.tensor([[[1.,4.,9.]]]))
    assert pos.argmax()==2 and neg.argmax()==0
    torch.testing.assert_close(pos.sum(-1),torch.ones(1,1))


def test_standard_ct_limit_and_energy_and_literal_variant():
    cv=data.transition(0);ct=data.transition(1e-7)
    np.testing.assert_allclose(cv,ct,atol=1e-6)
    for w in [.1,-.1]:
        state=np.array([0,10,0,5.]);next=data.transition(w)@state
        np.testing.assert_allclose(np.linalg.norm(next[[1,3]]),np.linalg.norm(state[[1,3]]),rtol=1e-12)
    assert not np.allclose(data.transition(.1),data.transition(.1,literal=True))


def test_data_repeatability_and_split_independence():
    a=data.generate(3,'train',frames=50);b=data.generate(3,'train',frames=50);c=data.generate(3,'validation',frames=50)
    np.testing.assert_array_equal(a['y'],b['y']);assert not np.array_equal(a['y'],c['y'])
    assert a['mode'].dtype==np.int64 and a['x'].shape==(3,50,4)
    assert np.isfinite(a['y']).all()


def test_fusion_normalization_is_causal_and_chunkable():
    torch.manual_seed(17);net=md.Ensemble('plain').eval()
    torch.nn.init.normal_(net.corrector.output.weight,std=.03);torch.nn.init.normal_(net.classifier.output.weight,std=.03)
    experts=torch.randn(2,30,3,4);y=torch.randn(2,30,2);v=torch.randn(2,30,3,2);s=torch.eye(2).expand(2,30,3,2,2)
    full,diag=net(experts,y,v,s);a,dd=net(experts[:,:15],y[:,:15],v[:,:15],s[:,:15]);b,_=net(experts[:,15:],y[:,15:],v[:,15:],s[:,15:],state=dd['state'])
    torch.testing.assert_close(torch.cat([a,b],1),full,atol=1e-6,rtol=1e-5)
    future=experts.clone();future[:,20:]+=50;changed,_=net(future,y,v,s)
    torch.testing.assert_close(changed[:,:20],full[:,:20])
    torch.testing.assert_close(diag['probability'].sum(-1),torch.ones(2,30))


def test_multitask_loss_and_gradients():
    torch.manual_seed(17);net=md.Ensemble('attention');e=torch.randn(2,25,3,4);y=torch.randn(2,25,2);v=torch.randn(2,25,3,2);s=torch.eye(2).expand(2,25,3,2,2)
    out,d=net(e,y,v,s);truth=torch.randn_like(out);labels=torch.randint(3,(2,25));loss,mse,ce=md.multitask_loss(out,truth,d['logits'],labels,2.)
    torch.testing.assert_close(loss,mse/2+.1*ce/np.log(3));loss.backward()
    for head in [net.corrector.output,net.classifier.output]:assert torch.isfinite(head.weight.grad).all() and head.weight.grad.abs().sum()>0


def test_gain_expert_state_updates_and_positive_nominal_S():
    A,H,G=data.models();q=G@G.T*.0004;r=np.eye(2)*.005
    net=md.GainExpert(A[0],H,q,r,hidden=16,fc1=24,fc2=12);y=torch.randn(2,30,2)
    out,v,s=net.rollout(y);assert out.shape==(2,30,4) and torch.isfinite(out).all()
    assert torch.linalg.eigvalsh(s).min()>0
    out[:,10:].square().mean().backward();assert net.project[-1].weight.grad.abs().sum()>0
    perturbed=y.clone();perturbed[:,20:]+=10;out2,_,_=net.rollout(perturbed)
    torch.testing.assert_close(out[:,:20],out2[:,:20])


def test_missing_expert_update_is_prediction_only():
    A,H,G=data.models();net=md.GainExpert(A[0],H,G@G.T*.0004,np.eye(2)*.005,hidden=16,fc1=24,fc2=12)
    state=net.initial(torch.tensor([[1.,2.]]));expected=state.posterior@net.A.T
    estimate,new,innovation,s=net.step(torch.tensor([[1e8,-1e8]]),state,torch.tensor([False]))
    torch.testing.assert_close(estimate,expected);torch.testing.assert_close(new.hidden,state.hidden)
    torch.testing.assert_close(innovation,torch.zeros_like(innovation))


def test_nominal_imm_control_is_causal_and_probabilities_normalized():
    A,H,G=data.models();y=torch.randn(2,25,2,dtype=torch.float64);valid=torch.ones(2,25,dtype=torch.bool);valid[:,15]=False
    args=[torch.tensor(A),torch.tensor(H),torch.tensor(G@G.T*.0004),torch.eye(2,dtype=torch.float64)*.005,torch.eye(3,dtype=torch.float64)*.9+torch.ones(3,3,dtype=torch.float64)/30]
    x,p=md.analytic_imm(y,valid,*args);y2=y.clone();y2[:,15]=1e7;xx,_=md.analytic_imm(y2,valid,*args)
    torch.testing.assert_close(xx,x);torch.testing.assert_close(p.sum(-1),torch.ones(2,25,dtype=torch.float64));assert torch.isfinite(x).all()

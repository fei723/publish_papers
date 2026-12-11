"""Structural checks: analytic equivalence, causality, memory, gradients and SPD."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import common
from candidates.structured_imm.adapter import build_model,prepare
from candidates.structured_imm.model import detach_state
from revision.consistent_imm import Spec,filter_imm
from cvct_core import make_models


def setup(learn=True):
    torch.set_num_threads(1);torch.manual_seed(17)
    a,h=make_models();spec=Spec(np.asarray(a),h[0],np.array([[.95,.05],[.05,.95]]),np.eye(4)*.62,np.eye(2)*150,(0,2),'cvct')
    net,unit=build_model(spec,dict(hidden=16,learn_noise=learn,learn_transition=learn))
    y=torch.randn(2,45,2,dtype=torch.float64)*12+torch.arange(45,dtype=torch.float64)[None,:,None]
    return spec,net,unit,y


def test_zero_modulation_matches_analytic_imm():
    spec,net,unit,y=setup();yn,_,offset=prepare(y,net.H,spec.position,unit)
    actual,_,diag=net.rollout(yn)
    for b in range(2):
        expected,prob,cov,_=filter_imm(y[b].numpy(),spec)
        np.testing.assert_allclose((actual*unit+offset)[b].detach(),expected,atol=1e-8,rtol=1e-8)
        np.testing.assert_allclose(diag['probability'][b].detach(),prob[2:],atol=1e-8)
        np.testing.assert_allclose(diag['covariance'][b].detach()*unit**2,cov[2:],atol=1e-7)


def test_chunking_preserves_hidden_and_filter_history():
    _,net,unit,y=setup()
    torch.nn.init.normal_(net.noise_head.weight,std=.03);torch.nn.init.normal_(net.transition_head.weight,std=.03)
    yn=y/unit;full,last,_=net.rollout(yn)
    first,state,_=net.rollout(yn[:,:24]);second,last2,_=net.rollout(yn[:,24:],detach_state(state))
    torch.testing.assert_close(torch.cat([first,second],1),full)
    torch.testing.assert_close(last.hidden,last2.hidden)
    assert not last2.hidden.equal(torch.zeros_like(last2.hidden))


def test_current_measurement_does_not_change_current_noise_prior():
    _,net,unit,y=setup()
    torch.nn.init.normal_(net.noise_head.weight,std=.05);torch.nn.init.normal_(net.transition_head.weight,std=.05)
    changed=y.clone();changed[:,15]+=30
    x,_,d=net.rollout(y/unit);xx,_,dd=net.rollout(changed/unit)
    for key in ['Q','R','transition']:
        torch.testing.assert_close(d[key][:,:14],dd[key][:,:14]) # includes t=15
    assert not torch.allclose(x[:,15],xx[:,15])
    assert not torch.allclose(d['R'][:,14],dd['R'][:,14]) # next step reacts


def test_gradients_reach_heads_and_recurrent_history():
    _,net,unit,y=setup()
    torch.nn.init.normal_(net.noise_head.weight,std=.01);torch.nn.init.normal_(net.transition_head.weight,std=.01)
    out,state,d=net.rollout(y/unit);loss=out[:,8:].square().mean()+.01*d['predictive_nll'].mean();loss.backward()
    for name in ['noise_head.weight','transition_head.weight','memory.weight_hh','embedding.0.weight']:
        grad=dict(net.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0,name
    assert torch.linalg.eigvalsh(d['Q']).min()>0
    assert torch.linalg.eigvalsh(d['R']).min()>0
    assert torch.linalg.eigvalsh(d['covariance']).min()>0
    torch.testing.assert_close(d['transition'].sum(-1),torch.ones_like(d['transition'][...,0]))
    torch.testing.assert_close(d['probability'].sum(-1),torch.ones_like(d['probability'][...,0]))


def test_ablation_switches_recover_baseline_parameters():
    _,net,unit,y=setup(learn=False)
    pi,q,r,_=net.parameters_from_history(torch.randn(2,16,dtype=torch.float64))
    torch.testing.assert_close(pi,net.transition0.expand_as(pi))
    torch.testing.assert_close(q,net.Q0.expand_as(q));torch.testing.assert_close(r,net.R0.expand_as(r))


def test_coordinate_roundtrip_and_checkpoint_factory(tmp_path):
    from candidates.structured_imm.adapter import build
    spec,net,unit,y=setup();x=torch.randn(2,45,4,dtype=torch.float64)
    yn,xn,offset=prepare(y,net.H,spec.position,unit,x=x)
    torch.testing.assert_close(yn*unit+offset@net.H.T,y)
    torch.testing.assert_close(xn*unit+offset,x)
    ck=tmp_path/'weights.pt';cfg=dict(hidden=16,learn_noise=True,learn_transition=True)
    torch.save(dict(architecture='structured_imm_v1',model_config=cfg,state={k:v.float() for k,v in net.state_dict().items()}),ck)
    prediction=build(ck,spec)(y[0].numpy());expected=filter_imm(y[0].numpy(),spec)[0]
    np.testing.assert_allclose(prediction,expected,atol=1e-4,rtol=1e-4)

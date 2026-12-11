"""Causality, initialization and archive compatibility of the new baseline."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baselines.ensknets import Fusion, expert_rollout, reference


def test_fusion_has_no_future_leak_and_initially_averages_experts():
    torch.manual_seed(17)
    net=Fusion(3).eval()
    experts=torch.randn(2,20,3,4)
    y=torch.randn(2,20,2)
    actual,_=net(experts,y)
    torch.testing.assert_close(actual,experts.mean(2))
    with torch.no_grad():
        net.corrector.output.weight.normal_()
        net.classifier.output.weight.normal_()
    prefix=net(experts,y)[0][:,:10]
    experts[:,10:]+=100
    y[:,10:]-=100
    torch.testing.assert_close(prefix,net(experts,y)[0][:,:10])


def test_expert_initialization_uses_observations_and_raw_identity_covariance():
    A=np.array([[1,1,0,0],[0,1,0,0],[0,0,1,1],[0,0,0,1.]])
    H=np.array([[1,0,0,0],[0,0,1,0.]])
    net=reference.GainExpert(A,H,np.eye(4)/150,np.eye(2)).eval()
    y=torch.randn(2,12,2)
    est=expert_rollout(net,y,np.sqrt(150))
    torch.testing.assert_close(est[:,:2,:][:,:,[0,2]],y[:,:2])
    assert not est[:,:2,:][:,:,[1,3]].any()
    changed=y.clone();changed[:,7:]+=10
    torch.testing.assert_close(est[:,:7],expert_rollout(net,changed,np.sqrt(150))[:,:7])


def test_archived_cvct_fusion_loads_without_key_translation():
    archive=Path(__file__).resolve().parents[2]/'development/ensknets_cvct/reports/completed_comparison_20261211/seed17/weights.pt'
    ck=torch.load(archive,map_location='cpu',weights_only=False)
    net=Fusion(2)
    net.load_state_dict(ck['state'],strict=True)
    net.eval()
    est,logits=net(torch.randn(1,12,2,4),torch.randn(1,12,2))
    assert torch.isfinite(est).all() and torch.isfinite(logits).all()

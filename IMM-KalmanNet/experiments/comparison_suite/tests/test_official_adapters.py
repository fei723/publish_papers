"""Preserve official single-sequence neural equations before GPU training."""
import copy,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from adapters.official import KalmanNet,SplitKalmanNet


def test_split_single_frame_matches_original_forward():
    torch.set_num_threads(1);torch.manual_seed(17);A=np.eye(4);A[0,1]=A[2,3]=.1;H=np.eye(4)[[0,2]];adapt=SplitKalmanNet(A,H);original=copy.deepcopy(adapt.kernel);original.initialize_hidden();adapt.reset_hidden(1)
    for _ in range(8):
        si=torch.randn(4)*.1;v=torch.randn(2)*.1;ds=torch.randn(4)*.1;dy=torch.randn(2)*.1
        p,s=original(si[:,None],v[:,None],ds[:,None],dy[:,None],torch.zeros(2,1),torch.tensor(H,dtype=torch.float32).reshape(-1,1));ap,ass=adapt.factors(si[None],v[None],ds[None],dy[None]);torch.testing.assert_close(ap[0],p,rtol=2e-5,atol=2e-6);torch.testing.assert_close(ass[0],s,rtol=2e-5,atol=2e-6)


def test_both_models_are_causal_and_reset_between_sequences():
    torch.set_num_threads(1);A=np.eye(4);A[0,1]=A[2,3]=.1;H=np.eye(4)[[0,2]];y=torch.randn(1,25,2)*.05
    for cls in [KalmanNet,SplitKalmanNet]:
        torch.manual_seed(17);net=cls(A,H);later=y.clone();later[:,15:]+=1
        with torch.no_grad():a=net.rollout(y).clone();b=net.rollout(later).clone();c=net.rollout(y).clone()
        torch.testing.assert_close(a[:,:15],b[:,:15],rtol=0,atol=0);torch.testing.assert_close(a,c,rtol=0,atol=0)


def test_split_batch_equals_independent_sequences():
    torch.set_num_threads(1);A=np.eye(4);H=np.eye(4)[[0,2]];net=SplitKalmanNet(A,H);y=torch.randn(3,15,2)*.05
    with torch.no_grad():batch=net.rollout(y).clone();singles=torch.cat([net.rollout(y[i:i+1]).clone() for i in range(3)])
    torch.testing.assert_close(batch,singles,rtol=2e-5,atol=2e-6)


def test_split_complete_filter_matches_original_runtime():
    import importlib
    from types import SimpleNamespace
    from adapters.official import working_directory
    path=ROOT/'vendor/Split-KalmanNet';sys.path.insert(0,str(path))
    try:
        with working_directory(path):original_module=importlib.import_module('GSSFiltering.filtering')
    finally:sys.path.remove(str(path))
    torch.set_num_threads(1);torch.manual_seed(17);A=torch.eye(4);A[0,1]=A[2,3]=.1;H=torch.eye(4)[[0,2]];y=torch.randn(1,20,2)*.05;adapt=SplitKalmanNet(A,H)
    system=SimpleNamespace(x_dim=4,y_dim=2,init_state=(torch.linalg.pinv(H)@y[0,1])[:,None],f=lambda x:A@x,g=lambda x:H@x,Jacobian_g=lambda x:H)
    original=original_module.Split_KalmanNet_Filter(system);original.kf_net=copy.deepcopy(adapt.kernel);original.reset(clean_history=True)
    with torch.no_grad():
        adapted=adapt.rollout(y).clone();results=[]
        for k in range(2,len(y[0])):original.filtering(y[0,k,:,None]);results.append(original.state_post[:,0].clone())
    torch.testing.assert_close(adapted[0,2:],torch.stack(results),rtol=2e-5,atol=2e-6)

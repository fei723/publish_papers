"""Numerical model derivatives, independent simulation, causal filters and neural APIs."""
import json,sys
from pathlib import Path
import numpy as np
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tasks.lorenz.model import propagate,specification
from tasks.lorenz.data import generate_split,calibrate
from tasks.lorenz.classical import ekf,imm_ekf
from tasks.lorenz.neural import torch_step,LorenzKalmanNet,LorenzSplitKalmanNet


def config():
    c=json.loads((ROOT/'configs/lorenz.json').read_text());c.update(steps=24,burn_steps=4)
    c['counts']={'train':3,'validation':2,'test':2};return c


@pytest.mark.parametrize('substeps',[1,3])
def test_rk4_full_discrete_jacobian(substeps):
    c=config();c['filter_substeps']=substeps;x=np.array([8.,-3.,22.]);f,F=propagate(x,c['parameters'],c['dt'],substeps,True)
    eps=1e-5;J=np.column_stack([(propagate(x+eps*e,c['parameters'],c['dt'],substeps)-propagate(x-eps*e,c['parameters'],c['dt'],substeps))/(2*eps) for e in np.eye(3)])
    np.testing.assert_allclose(F,J,atol=1e-8,rtol=1e-7)
    tensor=torch.tensor(x,dtype=torch.float64,requires_grad=True)
    np.testing.assert_allclose(torch_step(tensor,c).detach().numpy(),f,atol=1e-12)
    auto=torch.autograd.functional.jacobian(lambda z:torch_step(z,c),tensor)
    np.testing.assert_allclose(auto.numpy(),F,atol=1e-12)


def test_whole_trajectory_rng_partitioning_is_stable():
    c=config();a=generate_split(c,'train');b=generate_split(c,'train');grown=generate_split(c,'train',4)
    for key in a:np.testing.assert_array_equal(a[key],b[key]);np.testing.assert_array_equal(a[key],grown[key][:3])
    val=generate_split(c,'validation');test=generate_split(c,'test')
    hashes=[x.tobytes() for p in [a,val,test] for x in p['truth']]
    assert len(set(hashes))==len(hashes)
    cal=calibrate(c,a)
    assert np.linalg.eigvalsh(cal['q']).min()>0 and np.linalg.eigvalsh(cal['r']).min()>0


def test_classical_filters_are_causal_observed_initialized_and_batch_equivalent():
    c=config();train=generate_split(c,'train');spec=specification(c,calibrate(c,train));y=generate_split(c,'test')['observations'];other=y.copy();other[:,12:]+=1
    methods=[lambda z:ekf(z,spec),lambda z:imm_ekf(z,spec),lambda z:imm_ekf(z,spec,adaptive=True)]
    for fn in methods:
        a,u=fn(y);b,_=fn(other);single=np.concatenate([fn(z[None])[0] for z in y])
        np.testing.assert_array_equal(a[:,:12],b[:,:12]);np.testing.assert_allclose(a,single,atol=1e-12)
        np.testing.assert_array_equal(a[:,0],y[:,0]);assert np.isfinite(a).all()
        if u is not None:np.testing.assert_allclose(u.sum(-1),1,atol=1e-12)
    a,u=imm_ekf(y,spec,mismatched=True);b,_=imm_ekf(other,spec,mismatched=True)
    np.testing.assert_array_equal(a[:,:12],b[:,:12]);assert np.isfinite(a).all()


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_official_nonlinear_interfaces_causal_and_reinitialized(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA device')
    torch.set_num_threads(1);c=config();torch.manual_seed(17);y=torch.ones(2,8,3,device=device)+torch.randn(2,8,3,device=device)*.02
    for cls in [LorenzKalmanNet,LorenzSplitKalmanNet]:
        torch.manual_seed(17);net=cls(c,device);changed=y.clone();changed[:,5:]+=.1
        with torch.no_grad():a=net.rollout(y).clone();b=net.rollout(changed).clone();repeat=net.rollout(y).clone()
        assert a.shape==y.shape and torch.isfinite(a).all() and next(net.parameters()).is_cuda==(device=='cuda')
        torch.testing.assert_close(a[:,:5],b[:,:5],rtol=0,atol=0);torch.testing.assert_close(a,repeat,rtol=0,atol=0)

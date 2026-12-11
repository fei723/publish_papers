"""Input alignment, exact control map, masking and author-network equivalence."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tasks.core_matrix.data import load_task, audit, observation_for
from tasks.core_matrix.models import build, bias
from tasks.core_matrix.runner import tensors
from tasks.sensor_datasets.models import Model
from adapters.official import KalmanNet,SplitKalmanNet


def test_all_four_splits_and_real_robot_source():
    expected={'cvct':[20,8,50],'magni':[36,18,16,59],'mujoco':[30,6,30],'nclt':[22,2,3]}
    for name,counts in expected.items():
        task=load_task(name)
        report=audit(task)
        assert [x['records'] for x in report['splits'].values()]==counts
        if name=='magni':
            assert all(r['reference']['agent']=='DARKO_Robot' for rows in task.splits.values() for r in rows)
            assert all(r['mode'] is None for rows in task.splits.values() for r in rows)


def test_nclt_control_map_and_jacobian_exactly_match_existing_input_contract():
    task=load_task('nclt');ref=Model(task.metadata['source'])
    rng=np.random.default_rng(17)
    x=rng.normal(size=(3,6));u=rng.normal(size=(3,4))
    for j,hyp in enumerate([.9,1.,1.1]):
        expected,J=ref.f(x,u,hyp)
        actual=x@task.spec.a[j].T+bias(task,torch.tensor(u),j).numpy()[:,0]*task.unit
        np.testing.assert_allclose(actual,expected,atol=1e-12)
        np.testing.assert_allclose(J,np.broadcast_to(task.spec.a[j],J.shape))


def test_official_single_model_equations_preserved_for_planar_task():
    task=load_task('cvct');torch.manual_seed(17)
    y=torch.randn(2,20,2);valid=torch.ones(2,20,dtype=torch.bool)
    for method,kind in [('knet',KalmanNet),('split',SplitKalmanNet)]:
        new=build(task,method).float().eval()
        old=kind(task.spec.a[0],task.spec.h).float().eval()
        old.load_state_dict(new.net.state_dict())
        torch.testing.assert_close(new(y,valid)[0],old.rollout(y),rtol=1e-5,atol=1e-5)


def test_gps_mask_blocks_arbitrary_missing_values_for_every_estimator():
    task=load_task('nclt');record=task.splits['validation'][0]
    b=tensors(task,record,'validation',0,'cpu',frames=24)
    mask=b['valid'].clone();mask[:,8:15]=False
    y1=b['y'].clone();y2=y1.clone();y2[:,8:15]=1000
    for method in ['IMM_calibrated','IMM_adaptive','knet','split','ensknets','immkn']:
        torch.manual_seed(17);net=build(task,method).float().eval()
        with torch.no_grad():
            a=net(y1,mask,b['controls'])[0];z=net(y2,mask,b['controls'])[0]
        torch.testing.assert_close(a,z,rtol=1e-5,atol=1e-5)
        assert torch.isfinite(a).all()


def test_future_gps_and_controls_cannot_change_prefix():
    task=load_task('nclt');r=task.splits['validation'][0]
    b=tensors(task,r,'validation',0,'cpu',frames=20)
    for method in ['knet','split','ensknets','immkn']:
        torch.manual_seed(17);net=build(task,method).float().eval()
        with torch.no_grad():
            prefix=net(b['y'],b['valid'],b['controls'])[0][:,:10]
            y=b['y'].clone();u=b['controls'].clone();y[:,10:]+=10;u[:,10:]+=1
            changed=net(y,b['valid'],u)[0][:,:10]
        torch.testing.assert_close(prefix,changed,rtol=1e-5,atol=1e-5)


def test_same_outage_mask_and_observations_independent_of_estimator_seed():
    task=load_task('nclt');r=task.splits['validation'][0]
    a=observation_for(task,r,'validation',0,20)
    b=observation_for(task,r,'validation',0,20)
    np.testing.assert_equal(a['y'],b['y']);np.testing.assert_equal(a['valid'],b['valid'])
    assert a['outage_end']-a['outage_start']==20
    assert not a['valid'][a['outage_start']:a['outage_end']].any()


def test_nclt_rtk_is_paired_input_with_gps_priors_and_reference():
    from tasks.core_matrix.runner import signature
    gps=load_task('nclt','gps');rtk=load_task('nclt','rtk')
    assert signature(gps)==signature(rtk)
    np.testing.assert_array_equal(gps.spec.q,rtk.spec.q)
    np.testing.assert_array_equal(gps.spec.r,rtk.spec.r)
    for split in gps.splits:
        for a,b in zip(gps.splits[split],rtk.splits[split]):
            assert a['id']==b['id'] and a['skipped_prefix']==b['skipped_prefix']
            np.testing.assert_array_equal(a['x'],b['x'])
            np.testing.assert_array_equal(a['controls'],b['controls'])


def test_structured_training_gradients_finite_through_missing_interval():
    task=load_task('nclt');r=task.splits['train'][0]
    b=tensors(task,r,'train',0,'cpu',frames=24)
    b['valid'][:,8:15]=False
    net=build(task,'immkn').float()
    est,_=net(b['y'],b['valid'],b['controls'])
    loss=(est[:,2:]-b['x'][:,2:]).square().mean()
    loss.backward()
    grads=[p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert net.net.noise_head.weight.grad.abs().sum()>0

"""Imported time alignment, exact model derivatives and missing-GPS semantics."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tasks.sensor_datasets.models import Model
from tasks.sensor_datasets.engine import run
DATA=ROOT/'inputs/filternet_datasets_v1'


@pytest.mark.parametrize('family',['lorenz','nl_ucm','nclt'])
def test_process_and_measurement_jacobians(family):
    model=Model({'family':family});d=model.d;x=np.array([[8.,-3.,22.]]) if d==3 else np.array([[.4,.7]]) if d==2 else np.array([[10.,20.,.2,.3,.4,.05]])
    u=np.array([[.6,.7,.4,.03]]) if family=='nclt' else None;eps=1e-5
    pred,J=model.f(x,u);fd=np.column_stack([(model.f(x+eps*e,u)[0][0]-model.f(x-eps*e,u)[0][0])/(2*eps) for e in np.eye(d)])
    np.testing.assert_allclose(J[0],fd,atol=1e-8,rtol=1e-7)
    obs,H=model.h(x);fd=np.column_stack([(model.h(x+eps*e)[0][0]-model.h(x-eps*e)[0][0])/(2*eps) for e in np.eye(d)])
    np.testing.assert_allclose(H[0],fd,atol=1e-8,rtol=1e-7)


def test_taylor_model_matches_provided_generator():
    path=DATA/'source_snapshot/datasets_tools/synthetic_datasets/models.py'
    if not path.exists():pytest.skip('Import example datasets first')
    spec=importlib.util.spec_from_file_location('provided_synthetic_models',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source=module.LorenzSSM(3,3,5,.02,.002,mean_q=np.zeros(3),mean_r=np.zeros(3))
    x=np.random.default_rng(17).normal(0,10,(8,3));pred,_=Model({'family':'lorenz'}).f(x)
    np.testing.assert_allclose(pred,np.stack([source.f_linearize(z) for z in x]),atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize('method',['EKF_calibrated','IMM_EKF_calibrated','IMM_EKF_adaptive','IMM_EKF_mismatched'])
def test_missing_gps_is_prediction_only_and_future_is_not_used(method):
    model=Model({'family':'nclt'});y=np.full((1,14,2),np.nan);y[:,0]=[10,20];u=np.zeros((1,14,4));Q=np.eye(6)*.01;R=np.eye(2)*.1
    x,p,failure=run(model,y,u,Q,R,method)
    np.testing.assert_allclose(x[0,:,:2],np.tile([10,20],(14,1)),atol=1e-10);assert failure[0]==-1
    later=y.copy();later[:,9:]=[12,22];xx,_,_=run(model,later,u,Q,R,method)
    np.testing.assert_array_equal(x[:,:9],xx[:,:9]);np.testing.assert_allclose(p.sum(-1),1,atol=1e-12)


def test_aligned_low_noise_files_have_expected_observation_noise():
    if not DATA.exists():pytest.skip('Import example datasets first')
    for name in ['lorenz_q0.0001_r0.1','nl_ucm_q0.001_r0.001']:
        protocol=json.loads((DATA/'processed'/name/'protocol.json').read_text());mse=protocol['split_audit']['test']['measurement_residual_mse']
        np.testing.assert_allclose(mse,np.full(len(mse),protocol['r2']),rtol=.12)
    index=json.loads((DATA/'INDEX.json').read_text());assert len(index['entries'])==14


def test_candidate_factory_gets_observations_and_controls_not_truth(tmp_path,monkeypatch):
    import types
    from tasks.sensor_datasets import runner
    folder=tmp_path/'processed/case';folder.mkdir(parents=True)
    (folder/'protocol.json').write_text(json.dumps({'family':'nl_ucm','units':'dimensionless'}))
    x=np.stack([np.cos(np.arange(8)*.17),np.sin(np.arange(8)*.17)],-1)[None]
    y=np.stack([np.linalg.norm(x,axis=-1),np.arctan2(x[...,1],x[...,0])],-1)
    record={'truth':x,'observations':y};monkeypatch.setattr(runner,'verify',lambda _: {'entries':[{'id':'case','family':'nl_ucm','folder':'processed/case'}]})
    monkeypatch.setattr(runner,'load_records',lambda *_:[record])
    module=types.ModuleType('test_sensor_candidate');calls=[]
    def build(checkpoint,spec,device):
        assert checkpoint.is_file() and device=='cpu' and not hasattr(spec,'truth')
        def predict(observations,controls=None):
            assert controls is None;calls.append(observations.copy())
            return observations[:,0,None]*np.stack([np.cos(observations[:,1]),np.sin(observations[:,1])],-1)
        return predict
    module.build=build;monkeypatch.setitem(sys.modules,'test_sensor_candidate',module)
    weights=tmp_path/'interface_test_checkpoint';weights.write_text('test fixture, not trained model')
    runner.evaluate(tmp_path,tmp_path/'output','nl_ucm','test_sensor_candidate:build',str(weights),'interface_test')
    summary=json.loads((tmp_path/'output/summary.json').read_text());assert len(calls)==1 and summary[0]['mean_trajectory_rmse']<1e-12

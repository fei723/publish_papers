import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from revision.consistent_imm import Spec,filter_imm,joint_weights,spd


def test_mixing_preserves_previous_probability_marginal():
    rng=np.random.default_rng(4)
    for n in [2,4,5]:
        u=rng.dirichlet(np.ones(n));d=joint_weights(rng.normal(size=(n,n)),u)
        np.testing.assert_allclose(d.sum(1),u,atol=1e-12);assert d.min()>0


def test_indefinite_predictions_are_not_accepted_as_covariances():
    p=spd(np.diag([-1.,2.]));assert np.linalg.eigvalsh(p).min()>0


def test_future_observations_cannot_change_a_prefix_and_initialization_is_observed():
    a=np.array([[[1.,.1],[0.,1.]],[[1.,.1],[0.,.5]]]);h=np.array([[1.,0.]])
    s=Spec(a,h,np.array([[.9,.1],[.1,.9]]),np.eye(2)*.01,np.eye(1)*.04,(0,),'test')
    y=np.random.default_rng(3).normal(size=(30,1));other=y.copy();other[20:]+=100
    for adaptive in [False,True]:
        first=filter_imm(y,s,adaptive=adaptive);second=filter_imm(other,s,adaptive=adaptive)
        np.testing.assert_array_equal(first[0][:20],second[0][:20]);np.testing.assert_array_equal(first[1][:20],second[1][:20])
        assert np.linalg.eigvalsh(first[2][2:]).min()>0
        assert first[0][0,0]==y[0,0]


def test_learned_covariance_path_is_causal_and_preserves_psd():
    class Network:
        include_covariance_context=True
        def reset(self):pass
        def __call__(self,key,feature):
            if key=='mu':return np.array([-1.,2.,3.,-1.])
            if key=='Q':return np.array([-.1,.01,.01,.1])
            if key.startswith('P'):
                assert len(feature)==10
                return np.array([.2,.01,.01,.3])
            return np.array([-.5])
    a=np.array([[[1.,.1],[0.,1.]],[[1.,.1],[0.,.5]]]);h=np.array([[1.,0.]])
    s=Spec(a,h,np.array([[.9,.1],[.1,.9]]),np.eye(2)*.01,np.eye(1)*.04,(0,),'test')
    y=np.random.default_rng(4).normal(size=(30,1));later=y.copy();later[20:]+=10
    first=filter_imm(y,s,Network(),True,True);second=filter_imm(later,s,Network(),True,True)
    np.testing.assert_array_equal(first[0][:20],second[0][:20])
    assert first[3]['max_joint_marginal_error']<1e-12
    assert np.linalg.eigvalsh(first[2][2:]).min()>0


def test_batched_analytical_filter_matches_independent_scalar_trajectories():
    from revision.batched import filter_batch
    a=np.array([[[1.,.1],[0.,1.]],[[1.,.1],[0.,.5]]]);h=np.array([[1.,0.]])
    s=Spec(a,h,np.array([[.9,.1],[.1,.9]]),np.eye(2)*.01,np.eye(1)*.04,(0,),'test')
    ys=[np.random.default_rng(i).normal(size=(20+i,1)) for i in range(3)]
    for adaptive in [False,True]:
        batched=filter_batch(ys,s,adaptive=adaptive)
        for i,y in enumerate(ys):
            scalar=filter_imm(y,s,adaptive=adaptive)
            np.testing.assert_allclose(batched[0][i,:len(y)],scalar[0],atol=1e-10)
            np.testing.assert_allclose(batched[1][i,:len(y)],scalar[1],atol=1e-10)


def test_synthetic_mode_label_refers_to_current_transition():
    from revision.run_benchmark import reference_residuals
    a=np.array([np.eye(2),np.array([[1.,1.],[0.,1.]])]);mode=np.array([0,1,0,1,0,1]);x=np.zeros((len(mode),2));x[0]=[1,2]
    for k in range(1,len(x)):x[k]=a[mode[k]]@x[k-1]
    s=Spec(a,np.eye(2),np.ones((2,2))*.5,np.eye(2),np.eye(2),(0,1),'cvct')
    residual,_=reference_residuals(dict(x=x,mode=mode),s)
    np.testing.assert_array_equal(residual,np.zeros_like(residual))


def test_importing_legacy_plot_entry_does_not_reset_random_seeds():
    import importlib,torch
    import reproduce_paper
    np.random.seed(71);torch.manual_seed(71)
    state=np.random.get_state();tstate=torch.get_rng_state().clone()
    importlib.reload(reproduce_paper)
    np.testing.assert_array_equal(np.random.get_state()[1],state[1]);assert torch.equal(torch.get_rng_state(),tstate)


def test_batched_covariance_projection_is_positive_for_indefinite_inputs():
    from revision.batched import positive
    matrices=np.array([np.diag([-1.,2.]),[[1.,2.],[2.,1.]]])
    projected=positive(matrices)
    assert np.linalg.eigvalsh(projected).min()>0
    np.testing.assert_allclose(projected,projected.swapaxes(-1,-2),atol=1e-12)


def test_frozen_neural_window_is_repeatable_and_causal():
    import torch
    from revision.train_causal import Predictor
    from revision.run_benchmark import dataset
    root=Path(__file__).resolve().parents[1]/'artifacts/revision_20261210'
    bundle=torch.load(root/'models/release_mujoco_window_seed17/weights.pt',map_location='cpu',weights_only=False)
    torch.set_num_threads(1)
    spec,_,_,records,_=dataset('mujoco',root/'data/mujoco_10hz',1)
    y=records[0]['x'][:30,[0,2]]+np.random.default_rng(0).normal(0,.02,(30,2))
    first=filter_imm(y,spec,Predictor(bundle),True,True)
    repeated=filter_imm(y,spec,Predictor(bundle),True,True)
    changed=y.copy();changed[20:]+=1
    last=filter_imm(changed,spec,Predictor(bundle),True,True)
    np.testing.assert_array_equal(first[0],repeated[0])
    np.testing.assert_array_equal(first[0][:20],last[0][:20])
    np.testing.assert_array_equal(first[1][:20],last[1][:20])
    assert np.linalg.eigvalsh(first[2][2:]).min()>0

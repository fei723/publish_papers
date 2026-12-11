import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from converged_training import Plateau,fit_stage


def test_plateau_requires_warmup_patience_and_lr_reductions():
    tracker=Plateau(.001,3,100,2)
    assert not tracker.observe(10.,0,0)
    assert not tracker.observe(9.,10,0)
    assert not tracker.observe(9.001,20,2)
    assert not tracker.observe(9.002,100,1)
    assert tracker.observe(9.,110,2)
    assert not tracker.observe(8.9,120,2)


def test_stage_convergence_checkpoint_and_resume(tmp_path):
    torch.manual_seed(17);net=torch.nn.Linear(1,1)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    def loss():return net(torch.ones(2,1)).square().mean()
    def validate():return dict(group_balanced_position_rmse_m=1.,failed=0)
    def checkpoint(model,step,value):return dict(state=model.state_dict(),selected_step=step)
    policy=dict(max_updates=20,min_updates=2,patience_checks=3,relative_tolerance=.001,minimum_lr_reductions=1,lr_patience_checks=0,min_lr=1e-6,validation_every=1)
    result=fit_stage(net,[opt],loss,validate,checkpoint,tmp_path,np.random.default_rng(17),'cpu',policy)
    assert result['converged'] and (tmp_path/'STAGE_CONVERGED').exists()
    old={k:v.clone() for k,v in net.state_dict().items()}
    fit_stage(net,[opt],loss,validate,checkpoint,tmp_path,np.random.default_rng(17),'cpu',policy,resume=True)
    for k,v in net.state_dict().items():torch.testing.assert_close(v,old[k])
    (tmp_path/'STAGE_CONVERGED').unlink()
    recovered=fit_stage(net,[opt],loss,validate,checkpoint,tmp_path,np.random.default_rng(17),'cpu',policy,resume=True)
    assert recovered['step']==result['step']


def test_interrupted_training_replays_exact_optimizer_and_rng_state(tmp_path):
    import pytest
    policy=dict(max_updates=20,min_updates=4,patience_checks=3,relative_tolerance=.001,minimum_lr_reductions=1,lr_patience_checks=0,min_lr=1e-6,validation_every=2)
    def run(folder,resume=False,interrupt=False):
        torch.manual_seed(41);net=torch.nn.Linear(1,1);rng=np.random.default_rng(41);opt=torch.optim.Adam(net.parameters(),lr=.001);count=0
        def loss():
            nonlocal count
            if interrupt and count==5:raise RuntimeError('injected interruption')
            count+=1
            return net(torch.randn(2,1)+float(rng.normal())).square().mean()
        def validation():return dict(group_balanced_position_rmse_m=1.,failed=0)
        def checkpoint(m,s,v):return dict(state=m.state_dict(),selected_step=s)
        fit_stage(net,[opt],loss,validation,checkpoint,folder,rng,'cpu',policy,resume=resume)
    full=tmp_path/'full';split=tmp_path/'split'
    run(full)
    with pytest.raises(RuntimeError,match='injected'):run(split,interrupt=True)
    run(split,resume=True)
    a=torch.load(full/'last_training.pt',weights_only=False);b=torch.load(split/'last_training.pt',weights_only=False)
    assert a['step']==b['step']
    for k in a['model']:torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
    assert a['numpy_rng']==b['numpy_rng']
    torch.testing.assert_close(a['torch_rng_cpu'],b['torch_rng_cpu'],rtol=0,atol=0)
